//! IR optimizer: an ordered pipeline of rewrite passes over the arena [`Ir`],
//! ported from crashlink's `decomp/opt` package.
//!
//! # Framework
//!
//! A [`Pass`] is a name, a cheap [`Pass::gate`] (`should_run`) and a
//! `fn(&mut PassCtx) -> bool` returning whether it changed anything. The
//! ordered table lives in [`pipeline`]; **the order is load-bearing** and
//! mirrors `IRFunction.optimizers` in crashlink. Passes that other modules own
//! slot into the same table at the position noted by the `// slot:` comments.
//!
//! [`PassCtx`] bundles the bytecode, the function, the IR under rewrite, the
//! well-known type table and two lazily computed caches (the read
//! [`Census`](util::Census) and the user-register set) that are dropped
//! whenever a pass reports a change.
//!
//! The traversal and rewriting helpers (`walk_blocks`, `rewrite_expr`, ...)
//! and the shared analyses (`has_effects`, `expr_type`, structural equality)
//! live in [`util`].

use hlbc::opcodes::Opcode;
use hlbc::types::{Function, RefType};
use hlbc::Bytecode;

use crate::ir::*;

pub mod arraytypes;
pub mod arrays;
pub mod arrays_pattern;
pub mod cond;
pub mod dead;
pub mod flow;
pub mod fold;
pub mod inline_calls;
pub mod inliner;
pub mod loopcond;
pub mod loops;
pub mod strings;
pub mod switches;
pub mod util;

use util::{Census, TypeTable};

/// Everything a pass can see and mutate.
pub struct PassCtx<'a> {
    /// The bytecode image.
    pub code: &'a Bytecode,
    /// The function being decompiled.
    pub func: &'a Function,
    /// The IR under rewrite.
    pub ir: &'a mut Ir,
    /// Indices of the well-known types of `code`.
    pub tt: TypeTable,
    census: Option<Census>,
    user_regs: Option<Vec<bool>>,
}

impl<'a> PassCtx<'a> {
    /// Create a context; `tt` should be built once per image and reused.
    pub fn new(code: &'a Bytecode, func: &'a Function, ir: &'a mut Ir, tt: TypeTable) -> Self {
        PassCtx {
            code,
            func,
            ir,
            tt,
            census: None,
            user_regs: None,
        }
    }

    /// Read/write census of the current IR, computed on first use after the
    /// last [`invalidate`](Self::invalidate).
    pub fn census(&mut self) -> &Census {
        if self.census.is_none() {
            self.census = Some(Census::build(self.ir));
        }
        self.census.as_ref().unwrap()
    }

    /// Take ownership of the census (building it if needed) so a pass can
    /// consult it while mutating the IR. The cache is left empty.
    pub fn take_census(&mut self) -> Census {
        self.census.take().unwrap_or_else(|| Census::build(self.ir))
    }

    /// Drop cached analyses; call after mutating the IR when a later query in
    /// the same pass must see the change.
    pub fn invalidate(&mut self) {
        self.census = None;
        self.user_regs = None;
    }

    /// Type of expression `e`.
    pub fn ty(&self, e: ExprId) -> RefType {
        util::expr_type(self.code, &self.tt, self.ir, e)
    }

    /// Whether evaluating `e` may have observable effects.
    pub fn has_effects(&self, e: ExprId) -> bool {
        util::has_effects(self.code, &self.tt, self.ir, e)
    }

    /// Negated copy of a condition (see [`util::negate`]).
    pub fn negate(&mut self, cond: ExprId) -> ExprId {
        util::negate(self.code, &self.tt, self.ir, cond)
    }

    /// Whether `l` carries a name from the debug info.
    pub fn is_named(&self, l: LocalId) -> bool {
        self.ir[l].debug_name.is_some()
    }

    /// Whether `l` is a user variable: debug-named, or a temp living in a
    /// register that debug info names somewhere.
    pub fn is_user_local(&mut self, l: LocalId) -> bool {
        if self.is_named(l) {
            return true;
        }
        if self.user_regs.is_none() {
            let max = self.ir.locals.iter().map(|x| x.reg as usize + 1).max().unwrap_or(0);
            let mut regs = vec![false; max];
            for local in &self.ir.locals {
                if local.debug_name.is_some() {
                    regs[local.reg as usize] = true;
                }
            }
            self.user_regs = Some(regs);
        }
        self.user_regs.as_ref().unwrap()[self.ir[l].reg as usize]
    }

    /// Whether the function contains an opcode matching `pred`.
    pub fn has_op(&self, pred: impl Fn(&Opcode) -> bool) -> bool {
        self.func.ops.iter().any(pred)
    }
}

/// One optimizer pass.
pub struct Pass {
    /// Name, for diagnostics.
    pub name: &'static str,
    /// Cheap pre-check: `false` skips the pass entirely.
    pub gate: fn(&PassCtx) -> bool,
    /// Run the pass; returns whether the IR changed.
    pub run: fn(&mut PassCtx) -> bool,
}

fn always(_: &PassCtx) -> bool {
    true
}

fn any_stmt(ctx: &PassCtx, pred: impl Fn(&Stmt) -> bool) -> bool {
    ctx.ir.stmts.iter().any(pred)
}

fn has_cond(ctx: &PassCtx) -> bool {
    any_stmt(ctx, |s| matches!(s, Stmt::Conditional { .. }))
}
fn has_loop(ctx: &PassCtx) -> bool {
    any_stmt(ctx, |s| {
        matches!(
            s,
            Stmt::While { .. } | Stmt::PrimitiveLoop { .. } | Stmt::ForEach { .. } | Stmt::IntRange { .. }
        )
    })
}
fn has_primitive_loop_or_while(ctx: &PassCtx) -> bool {
    any_stmt(ctx, |s| matches!(s, Stmt::While { .. } | Stmt::PrimitiveLoop { .. }))
}
fn has_new_op(ctx: &PassCtx) -> bool {
    ctx.has_op(|o| matches!(o, Opcode::New { .. }))
}
fn has_trap_op(ctx: &PassCtx) -> bool {
    ctx.has_op(|o| matches!(o, Opcode::Trap { .. }))
}
fn has_assign(ctx: &PassCtx) -> bool {
    any_stmt(ctx, |s| matches!(s, Stmt::Assign { .. }))
}
fn has_try(ctx: &PassCtx) -> bool {
    any_stmt(ctx, |s| matches!(s, Stmt::TryCatch { .. }))
}
fn is_constructor(ctx: &PassCtx) -> bool {
    &*ctx.func.name(ctx.code) == "__constructor__"
}
fn has_enum_construct(ctx: &PassCtx) -> bool {
    ctx.ir.exprs.iter().any(|e| matches!(e, Expr::EnumConstruct { .. }))
}

macro_rules! pass {
    ($name:literal, $gate:expr, $run:path) => {
        Pass {
            name: $name,
            gate: $gate,
            run: $run,
        }
    };
}

/// The ordered optimizer pipeline: a 1:1 port of crashlink's
/// `IRFunction.optimizers` list (function.py), restricted to passes ported in
/// this crate. Each entry runs its gate, then the pass; a `true` return
/// invalidates the type census.
pub fn pipeline() -> &'static [Pass] {
    static PIPELINE: &[Pass] = &[
        pass!("BlockFlattener", always, flow::block_flattener),
        pass!("DefaultArgumentRecovery", fold::default_argument_recovery_gate, fold::default_argument_recovery),
        pass!("InterfaceCacheCollapser", has_cond, fold::interface_cache_collapser),
        pass!("ConstructorFolder", has_new_op, fold::constructor_folder),
        pass!("EnumConstructorFolder", has_enum_construct, fold::enum_constructor_folder),
        pass!("PrimitiveJumpLifter", inliner::primitive_jump_lifter_gate, inliner::primitive_jump_lifter),
        pass!("ChainAssignFolder", has_assign, fold::chain_assign_folder),
        pass!("GlobalStringOptimizer", strings::global_string_optimizer_gate, strings::global_string_optimizer),
        pass!("StringIntConcatOptimizer", strings::string_int_concat_optimizer_gate, strings::string_int_concat_optimizer),
        pass!("ConditionInliner", inliner::condition_inliner_gate, inliner::condition_inliner),
        pass!("DynamicMethodInitEliminator", is_constructor, fold::dynamic_method_init_eliminator),
        pass!("ArrayGrowGuardEliminator", has_cond, arrays::array_grow_guard_eliminator),
        pass!("LoopConditionOptimizer", has_primitive_loop_or_while, loopcond::loop_condition_optimizer),
        pass!("SelfAssignOptimizer", has_assign, flow::self_assign_optimizer),
        pass!("RedundantContinueEliminator", has_loop, flow::redundant_continue_eliminator),
        pass!("LoopTailContinueFolder", has_loop, flow::loop_tail_continue_folder),
        pass!("CopyPropOptimizer", inliner::copy_prop_optimizer_gate, inliner::copy_prop_optimizer),
        pass!("BoolMaterializationCollapser", has_cond, cond::bool_materialization_collapser),
        pass!("ShiftConstantOptimizer", has_assign, dead::shift_constant_optimizer),
        pass!("ElseFlattener", has_cond, flow::else_flattener),
        pass!("ConstructorFolder", has_new_op, fold::constructor_folder),
        pass!("TempAssignmentInliner(conservative)", inliner::temp_inliner_conservative_gate, inliner::temp_inliner_conservative),
        pass!("TempAssignmentInliner(aggressive)", inliner::temp_inliner_aggressive_gate, inliner::temp_inliner_aggressive),
        pass!("StringAllocOptimizer", strings::string_alloc_optimizer_gate, strings::string_alloc_optimizer),
        pass!("StringAllocInliner", strings::string_alloc_inliner_gate, strings::string_alloc_inliner),
        pass!("SequentialTempFolder", has_assign, dead::sequential_temp_folder),
        pass!("DeadTempEliminator", has_assign, dead::dead_temp_eliminator),
        pass!("DeadCodeEliminator", always, flow::dead_code_eliminator),
        pass!("ArrayPatternOptimizer", arrays_pattern::array_pattern_optimizer_gate, arrays_pattern::array_pattern_optimizer),
        pass!("NativeArrayAllocOptimizer", arrays_pattern::native_array_alloc_optimizer_gate, arrays_pattern::native_array_alloc_optimizer),
        pass!("ArrayObjWrapperOptimizer", arrays_pattern::array_obj_wrapper_optimizer_gate, arrays_pattern::array_obj_wrapper_optimizer),
        pass!("NativeMapAllocOptimizer", arrays_pattern::native_map_alloc_optimizer_gate, arrays_pattern::native_map_alloc_optimizer),
        pass!("BytesAllocOptimizer", arrays_pattern::bytes_alloc_optimizer_gate, arrays_pattern::bytes_alloc_optimizer),
        pass!("TempAssignmentInliner(past_kills)", inliner::temp_inliner_past_kills_gate, inliner::temp_inliner_past_kills),
        pass!("TempAssignmentInliner(move_reads)", inliner::temp_inliner_move_reads_gate, inliner::temp_inliner_move_reads),
        pass!("ArrayPatternOptimizer", arrays_pattern::array_pattern_optimizer_gate, arrays_pattern::array_pattern_optimizer),
        pass!("ArrayObjBoundsCheckCollapser", has_cond, arrays::array_obj_bounds_check_collapser),
        pass!("LoopConditionOptimizer(retry)", has_primitive_loop_or_while, loopcond::loop_condition_optimizer_retry),
        pass!("VoidAssignOptimizer", has_assign, flow::void_assign_optimizer),
        pass!("DeadCodeEliminator", always, flow::dead_code_eliminator),
        pass!("SelfAssignOptimizer", has_assign, flow::self_assign_optimizer),
        pass!("TraceOptimizer", strings::trace_optimizer_gate, strings::trace_optimizer),
        pass!("TempAssignmentInliner(move_reads)", inliner::temp_inliner_move_reads_gate, inliner::temp_inliner_move_reads),
        pass!("ConditionInliner", inliner::condition_inliner_gate, inliner::condition_inliner),
        pass!("AnonObjectLiteralOptimizer", has_new_op, fold::anon_object_literal_optimizer),
        pass!("StringConcatFolder", strings::string_concat_folder_gate, strings::string_concat_folder),
        pass!("IntSwitchOptimizer", switches::int_switch_gate, switches::int_switch),
        pass!("TerminalValueInliner", inliner::terminal_value_inliner_gate, inliner::terminal_value_inliner),
        pass!("DeadTempEliminator", has_assign, dead::dead_temp_eliminator),
        pass!("DeadCodeEliminator", always, flow::dead_code_eliminator),
        pass!("BlockFlattener", always, flow::block_flattener),
        pass!("LoopRerollOptimizer", loops::loop_reroll_gate, loops::loop_reroll),
        pass!("UnrolledLoopRerollOptimizer", loops::unrolled_loop_reroll_gate, loops::unrolled_loop_reroll),
        pass!("ForEachLoopOptimizer", loops::for_each_loop_gate, loops::for_each_loop),
        pass!("IntRangeLoopOptimizer", loops::int_range_loop_gate, loops::int_range_loop),
        pass!("TempAssignmentInliner(move_reads)", inliner::temp_inliner_move_reads_gate, inliner::temp_inliner_move_reads),
        pass!("ConstructorFolder", has_new_op, fold::constructor_folder),
        pass!("DeadTempEliminator", has_assign, dead::dead_temp_eliminator),
        pass!("DeadCodeEliminator", always, flow::dead_code_eliminator),
        pass!("DowncastRecovery", has_cond, fold::downcast_recovery),
        pass!("BoolMaterializationCollapser", has_cond, cond::bool_materialization_collapser),
        pass!("DeadStoreEliminator", has_assign, dead::dead_store_eliminator),
        pass!("DeadAssignmentEliminator", has_assign, dead::dead_assignment_eliminator),
        pass!("GuardOrMerger", has_cond, cond::guard_or_merger),
        pass!("LoopTailContinueFolder", has_loop, flow::loop_tail_continue_folder),
        pass!("RedundantRecomputeEliminator", has_assign, dead::redundant_recompute_eliminator),
        pass!("ShortCircuitValueRecovery", has_cond, cond::short_circuit_value_recovery),
        pass!("TernaryRecovery", has_cond, cond::ternary_recovery),
        pass!("EmptyConditionalNormalizer", has_cond, flow::empty_conditional_normalizer),
        pass!("TerminalValueInliner", inliner::terminal_value_inliner_gate, inliner::terminal_value_inliner),
        pass!("ArrayObjBoundsCheckCollapser", has_cond, arrays::array_obj_bounds_check_collapser),
        pass!("ArrayGuardResidueEliminator", has_assign, arrays::array_guard_residue_eliminator),
        pass!("TypedCatchOptimizer", fold::typed_catch_optimizer_gate, fold::typed_catch_optimizer),
        pass!("EnumSwitchOptimizer", switches::enum_switch_gate, switches::enum_switch),
        pass!("GuardClauseNormalizer", has_cond, flow::guard_clause_normalizer),
        pass!("NullableDefaultRecovery", fold::nullable_default_recovery_gate, fold::nullable_default_recovery),
        pass!("InlineCallRecovery", inline_calls::inline_call_recovery_gate, inline_calls::inline_call_recovery),
        pass!("PosInfosFolder", has_assign, fold::pos_infos_folder),
        pass!("PostIncrementRecovery", has_assign, fold::post_increment_recovery),
        pass!("CastCheckRecovery", has_cond, fold::cast_check_recovery),
        pass!("TempAssignmentInliner(final)", inliner::temp_inliner_final_gate, inliner::temp_inliner_final),
    ];
    PIPELINE
}

fn has_trap_op_and_try(ctx: &PassCtx) -> bool {
    has_trap_op(ctx) && has_try(ctx)
}

/// Run the whole pipeline over `ir`. Builds the type table from `code`; use
/// [`optimize_with`] to share one table across many functions.
pub fn optimize(code: &Bytecode, func: &Function, ir: &mut Ir) {
    optimize_with(code, func, ir, TypeTable::new(code));
}

/// [`optimize`] with a caller-provided type table (built once per image).
pub fn optimize_with(code: &Bytecode, func: &Function, ir: &mut Ir, tt: TypeTable) {
    let mut ctx = PassCtx::new(code, func, ir, tt);
    for pass in pipeline() {
        if (pass.gate)(&ctx) && (pass.run)(&mut ctx) {
            ctx.invalidate();
        }
    }
}
