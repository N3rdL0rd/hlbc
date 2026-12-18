//! Arena-based intermediate representation, ported from crashlink's
//! `crashlink/decomp/ir.py`.
//!
//! # Design
//!
//! Instead of a mutable pointer-linked tree (Python) or `Rc<RefCell<..>>` (the
//! naive Rust translation), every statement and expression lives in a flat
//! arena ([`Ir::stmts`] / [`Ir::exprs`]) and is referenced by index
//! ([`StmtId`] / [`ExprId`]). Passes rewrite nodes in place, splice vectors,
//! or remap indices - no refcount traffic, no deep clones, cache-friendly
//! traversal. Opcodes are referenced by index into `Function::ops` rather
//! than copied into the tree.
//!
//! SSA-ish locals live in [`Ir::locals`], keyed by [`LocalId`]; identity is
//! the index itself (crashlink compared locals by name+type, which can
//! conflate distinct values; index identity is exact).

use std::ops::Index;

use hlbc::types::{RefBytes, RefEnumConstruct, RefField, RefFun, RefGlobal, RefString, RefType};

/// Index of a statement in [`Ir::stmts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StmtId(pub u32);
/// Index of an expression in [`Ir::exprs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExprId(pub u32);
/// Index of a local in [`Ir::locals`]. Unique per SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalId(pub u32);

impl From<StmtId> for usize {
    fn from(id: StmtId) -> Self {
        id.0 as usize
    }
}
impl From<ExprId> for usize {
    fn from(id: ExprId) -> Self {
        id.0 as usize
    }
}
impl From<LocalId> for usize {
    fn from(id: LocalId) -> Self {
        id.0 as usize
    }
}

/// Arithmetic operator. Signed/unsigned division and shifts stay distinct
/// (they render differently and have different semantics), mirroring
/// crashlink's `IRArithmetic.ArithmeticType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    SDiv,
    UDiv,
    SMod,
    UMod,
    Shl,
    SShr,
    UShr,
    And,
    Or,
    Xor,
}

impl ArithOp {
    /// Surface operator symbol, independent of signedness.
    pub fn symbol(self) -> &'static str {
        match self {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            ArithOp::SDiv | ArithOp::UDiv => "/",
            ArithOp::SMod | ArithOp::UMod => "%",
            ArithOp::Shl => "<<",
            ArithOp::SShr => ">>",
            ArithOp::UShr => ">>>",
            ArithOp::And => "&",
            ArithOp::Or => "|",
            ArithOp::Xor => "^",
        }
    }
}

/// Comparison / boolean operator, mirroring `IRBoolExpr.CompareType`.
///
/// The `Not*` forms exist because ordered comparisons are not complements on
/// floats (NaN makes all four false): inverting `a < b` for float operands
/// preserves an explicit negation rather than swapping to `a >= b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoolOp {
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
    ULt,
    UGte,
    NotLt,
    NotLte,
    NotGt,
    NotGte,
    IsNull,
    IsNotNull,
    IsTrue,
    IsFalse,
    True,
    False,
    Not,
    /// Synthesized short-circuit combinator; both sides are full boolean
    /// expressions, not plain operands.
    And,
    Or,
}

impl BoolOp {
    /// Symbol used when rendering, when it has one.
    pub fn symbol(self) -> &'static str {
        match self {
            BoolOp::Eq => "==",
            BoolOp::Neq => "!=",
            BoolOp::Lt | BoolOp::NotGte => "<",
            BoolOp::Lte | BoolOp::NotGt => "<=",
            BoolOp::Gt | BoolOp::NotLte => ">",
            BoolOp::Gte | BoolOp::NotLt => ">=",
            BoolOp::ULt => "<",
            BoolOp::UGte => ">=",
            BoolOp::IsNull => "null",
            BoolOp::IsNotNull => "null",
            BoolOp::IsTrue | BoolOp::True => "true",
            BoolOp::IsFalse | BoolOp::False => "false",
            BoolOp::Not => "!",
            BoolOp::And => "&&",
            BoolOp::Or => "||",
        }
    }
}

/// Kind of a call, mirroring `IRCall.CallType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallKind {
    /// Plain function reference (`f(x)`).
    Func,
    /// Native library function.
    Native,
    /// Method call on `this` (`this.m(x)`).
    This,
    /// Closure call (`closure(x)`).
    Closure,
    /// Method call on an object (`obj.m(x)`).
    Method,
}

/// A constant value. Indices are resolved against the [`hlbc::Bytecode`] at
/// render time instead of storing resolved values per node.
#[derive(Debug, Clone, PartialEq)]
pub enum Const {
    Int(i32),
    Float(f64),
    Bool(bool),
    Bytes(RefBytes),
    Str(RefString),
    Null,
    Fun(RefFun),
    /// Global slot holding an object's static-class type (the `obj` of a
    /// `SetGlobal`/`GetGlobal` pair).
    GlobalObj(RefGlobal),
    /// A runtime type value (`Type` op): the class/enum/primitive it names.
    /// The second field is the global the class object was loaded for, when
    /// the `Type` op was the operand of a `SetGlobal` (crashlink
    /// `IRConst.original_index`); used to recover which primitive a
    /// `hl.BaseType` global stands for.
    Type(RefType, Option<RefGlobal>),
    /// A global slot that holds a string constant, named by recovered value
    /// (created by optimizer passes, not by the lifter).
    GlobalStr(Box<str>),
}

/// A position-info field name (`?pos:haxe.PosInfos` and `trace` position
/// metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PosField {
    FileName,
    LineNumber,
    ClassName,
    MethodName,
    Custom(Box<str>),
}

impl PosField {
    pub fn as_str(&self) -> &str {
        match self {
            PosField::FileName => "fileName",
            PosField::LineNumber => "lineNumber",
            PosField::ClassName => "className",
            PosField::MethodName => "methodName",
            PosField::Custom(name) => name,
        }
    }
}

/// Value of a position metadata field.
#[derive(Debug, Clone, PartialEq)]
pub enum PosValue {
    Str(Box<str>),
    Int(i32),
}

/// A case key of a [`Stmt::Switch`]. `Const::Int` for int switches,
/// `Const::Str`/`GlobalStr` for string switches.
pub type CaseKey = Const;

/// One SSA-ish local. Created per register by the lifter, split whenever a
/// register's debug name changes or a named register is silently overwritten.
#[derive(Debug, Clone)]
pub struct Local {
    pub name: Box<str>,
    /// The debug info's name for this variable, before the lifter renamed it
    /// to disambiguate (`e` became `e1`).
    pub debug_name: Option<Box<str>>,
    /// Origin VM register.
    pub reg: u32,
    /// SSA split version within the register.
    pub version: u32,
    /// Register type.
    pub ty: RefType,
    /// Index of the op that introduced this value, when known.
    pub defining_op: Option<u32>,
    pub flags: LocalFlags,
    /// Element type of an erased `Array<T>` local, recovered by the array
    /// element-type passes (crashlink `IRLocal.array_elem_type`).
    pub array_elem: Option<RefType>,
    /// Element type of a native array bound to this local, recovered by the
    /// native-array passes (crashlink `IRLocal.native_elem_type`).
    pub native_elem: Option<RefType>,
}

/// Per-local flags, mirroring the ad-hoc boolean attributes crashlink sets on
/// `IRLocal` from the recovery passes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalFlags(pub u32);

impl LocalFlags {
    pub const UNSIGNED: Self = Self(1 << 0);
    pub const ENUM_BINDING: Self = Self(1 << 1);
    /// Bound to a `Native.alloc_array` result.
    pub const NATIVE_ARRAY: Self = Self(1 << 2);
    /// Bound to one of HL's raw map abstract allocators.
    pub const NATIVE_MAP: Self = Self(1 << 3);

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    pub fn set(&mut self, flag: Self) {
        self.0 |= flag.0;
    }
    pub fn clear(&mut self, flag: Self) {
        self.0 &= !flag.0;
    }
}

/// One slot of a proven enum constructor pattern, mirroring the slot values
/// of crashlink's `IREnumPattern.slots`.
#[derive(Debug, Clone)]
pub enum EnumPatternSlot {
    /// The slot binds to this local (either a real destination recovered from
    /// the case body, or a fresh `enumParamN` binding).
    Local(LocalId),
    /// The slot matches a literal constant (`case A(0, "x")`).
    Literal(Const),
    /// The slot holds a nested constructor pattern (`case A(B(x))`).
    Pattern(Box<EnumPattern>),
}

/// A proven enum constructor pattern attached to a [`Stmt::Switch`] case,
/// mirroring crashlink's `IREnumPattern`. `enum_ty` is the type of the enum
/// value switched on; `slots` maps a constructor parameter index to what the
/// case proved about it.
#[derive(Debug, Clone)]
pub struct EnumPattern {
    /// The enum type the pattern matches against.
    pub enum_ty: RefType,
    /// Index of the matched constructor in `Type::Enum::constructs`.
    pub constructor_index: u32,
    /// Proven facts per constructor parameter, sorted by parameter index.
    pub slots: Vec<(u32, EnumPatternSlot)>,
}

impl EnumPattern {
    /// The slot bound to parameter `index`, if any.
    pub fn slot(&self, index: u32) -> Option<&EnumPatternSlot> {
        self.slots
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, s)| s)
    }

    /// The [`LocalId`] bound to parameter `index`, if the slot is a local.
    pub fn binding(&self, index: u32) -> Option<LocalId> {
        match self.slot(index) {
            Some(EnumPatternSlot::Local(l)) => Some(*l),
            _ => None,
        }
    }
}

/// A statement. Control-flow statements own their nested blocks as
/// [`StmtId`]s of `Stmt::Block` nodes.
#[derive(Debug, Clone)]
pub enum Stmt {
    /// A sequence of statements. The function's root is one of these.
    Block(Vec<StmtId>),
    /// Assignment of a value to a local / field / array slot / global.
    Assign {
        target: ExprId,
        value: ExprId,
    },
    /// `if (cond) { then } else { else }`.
    Conditional {
        cond: ExprId,
        then_blk: StmtId,
        else_blk: StmtId,
    },
    /// `while (cond) { body }`. `comment` is free text passes may attach.
    While {
        cond: ExprId,
        body: StmtId,
        comment: Option<Box<str>>,
    },
    /// Pre-lifting loop shape: condition block + body block. Later passes
    /// turn it into a proper [`Stmt::While`] (or a `for` form).
    PrimitiveLoop {
        cond: StmtId,
        body: StmtId,
    },
    /// `for (elem in array) { body }`.
    ForEach {
        elem: LocalId,
        array: ExprId,
        body: StmtId,
        comment: Option<Box<str>>,
    },
    /// `for (elem in start...end) { body }`.
    IntRange {
        elem: LocalId,
        start: ExprId,
        end: ExprId,
        body: StmtId,
        comment: Option<Box<str>>,
    },
    Break,
    /// `continue`; `synthetic` marks one the lifter wrote out for a plain
    /// jump back to the loop header that other code follows. Optimizers may
    /// restructure synthetic ones away, unlike a source `continue`.
    Continue {
        synthetic: bool,
    },
    Return {
        value: Option<ExprId>,
    },
    Throw {
        value: ExprId,
    },
    /// Simplified `trace()` call with its position metadata and the extra
    /// `trace(msg, a, b)` arguments lowered into `customParams`.
    Trace {
        msg: ExprId,
        pos: Vec<(PosField, PosValue)>,
        extra_args: Vec<ExprId>,
    },
    /// Structured try/catch; `extra_catches` holds restored later clauses.
    TryCatch {
        try_blk: StmtId,
        catch_local: Option<LocalId>,
        catch_blk: StmtId,
        /// Whether the source spelled an explicit `catch (e: Dynamic)`.
        explicit_catch_type: bool,
        extra_catches: Vec<(LocalId, StmtId)>,
    },
    /// `switch (value) { case k: body, ... default: ... }`. `case_aliases`
    /// holds extra values sharing a body (`case a, b:`) grouped per case index.
    /// `enum_patterns` holds proven constructor patterns for enum-valued
    /// switches (crashlink's `IRSwitch.enum_patterns`), keyed by the same
    /// [`CaseKey`] used in `cases`/`case_aliases`.
    Switch {
        value: ExprId,
        cases: Vec<(CaseKey, StmtId)>,
        default: StmtId,
        case_aliases: Vec<Vec<CaseKey>>,
        enum_patterns: Vec<(CaseKey, EnumPattern)>,
    },
    /// Write to an `hl.Ref`: `r.set(value)`.
    RefSet {
        reference: ExprId,
        value: ExprId,
    },
    /// A raw native function entry with no HL bytecode.
    NativeStub {
        native: RefFun,
    },
    /// An opcode that has not been lifted into a higher-level form;
    /// `op_index` indexes [`hlbc::types::Function::ops`].
    Unlifted {
        op_index: u32,
        dst_type: Option<RefType>,
    },
    /// An expression evaluated for its side effects (`f(x);`), the
    /// equivalent of crashlink's bare `IRCall`/`IRConst` statements.
    Expr {
        expr: ExprId,
    },
}

/// An expression.
#[derive(Debug, Clone)]
pub enum Expr {
    Local {
        local: LocalId,
    },
    Arithmetic {
        op: ArithOp,
        left: ExprId,
        right: ExprId,
        /// Lifted from Incr/Decr: source `x++` rather than `x += 1`.
        step: bool,
    },
    /// Numeric negation (`-x`).
    Neg {
        expr: ExprId,
    },
    /// Boolean negation (`!x`).
    Not {
        expr: ExprId,
    },
    /// Fetch a value's runtime type (`Type.getDynamic(x)`).
    TypeOf {
        expr: ExprId,
        ty: RefType,
    },
    /// Read a runtime type's kind tag (`t.kind`).
    TypeKind {
        expr: ExprId,
        ty: RefType,
    },
    /// Comparison / boolean expression. `left` is absent for the unary forms.
    Bool {
        op: BoolOp,
        left: Option<ExprId>,
        right: Option<ExprId>,
    },
    Const {
        value: Const,
    },
    /// An assignment used as a value: `(target = value)`.
    Store {
        target: ExprId,
        value: ExprId,
    },
    /// `target++` / `target--` used as a value.
    PostIncrement {
        target: ExprId,
        delta: i32,
    },
    /// Function call. `target` is the callee expression: a `Const::Fun` /
    /// `Const::GlobalObj` (static access), a field (method), or the closure
    /// value for [`CallKind::Closure`]; `None` for [`CallKind::This`].
    Call {
        kind: CallKind,
        target: Option<ExprId>,
        args: Vec<ExprId>,
        /// A closure called through a Dynamic value: the callee type may have
        /// been lost to inlining.
        dynamic_callee: bool,
        /// `(null-check op index, call op index)` when the call's receiver was
        /// null-checked earlier in the same block (HL checks a receiver before
        /// evaluating the arguments).
        receiver_checked: Option<(u32, u32)>,
        /// Trailing arguments the callee fills with its declared defaults and
        /// that the caller left out (crashlink `IRCall.omitted_trailing`),
        /// set by `IRDefaultArgumentRecovery`.
        omitted_trailing: u32,
    },
    /// An unlifted conditional jump, kept for later passes to fold back into
    /// `if`/`while` shapes.
    PrimitiveJump {
        op_index: u32,
        left: Option<ExprId>,
        right: Option<ExprId>,
        cond: Option<ExprId>,
        /// Either edge can be the jump-out, not just the false edge.
        exit_on_true: bool,
    },
    /// Object field access `obj.field`. `dynamic` marks a DynGet/DynSet the
    /// compiler typed as Dynamic.
    Field {
        target: ExprId,
        field: RefField,
        name: Box<str>,
        ty: RefType,
        dynamic: bool,
    },
    /// A closure bound to a captured object (`InstanceClosure` with no
    /// resolvable method name).
    BoundClosure {
        fun: RefFun,
        obj: ExprId,
    },
    /// Allocation `new T(args)` (also `{}` for DynObj).
    New {
        ty: RefType,
        args: Vec<ExprId>,
    },
    /// `new hl.NativeArray<E>(size)`.
    NativeArrayNew {
        array_ty: RefType,
        elem_ty: RefType,
        size: ExprId,
    },
    /// `new hl.types.BytesMap()` and friends, recovered from a raw map
    /// abstract allocator.
    NativeMapNew {
        abstract_ty: RefType,
        class_name: Box<str>,
    },
    /// `new hl.Bytes(size)`.
    BytesNew {
        bytes_ty: RefType,
        size: ExprId,
    },
    /// `cond ? then : otherwise`.
    Ternary {
        cond: ExprId,
        then_expr: ExprId,
        else_expr: ExprId,
        result_ty: RefType,
    },
    /// `value ?? default`.
    NullCoalesce {
        value: ExprId,
        default: ExprId,
        result_ty: RefType,
    },
    /// Type cast `(T)expr`.
    Cast {
        target_ty: RefType,
        expr: ExprId,
        /// Written as `cast e` (untyped target).
        untyped: bool,
        /// An UnsafeCast: the compiler read a `Dynamic<T>` as `T`, unchecked.
        unsafe_: bool,
    },
    /// `cast(value, Class)` spelled through a type check + throw.
    ClassCast {
        value: ExprId,
        class_ref: ExprId,
    },
    /// `Std.downcast(value, Class)`.
    Downcast {
        value: ExprId,
        class_ref: ExprId,
    },
    /// Convert a value to its string representation (`string(x)`).
    StringConvert {
        value: ExprId,
    },
    /// Array literal `[a, b, c]`.
    ArrayLiteral {
        elements: Vec<ExprId>,
        container_ty: Option<RefType>,
        /// Element type recovered for this literal by the array pattern
        /// passes (crashlink `IRArrayLiteral.recovered_elem_type`).
        recovered_elem: Option<RefType>,
    },
    /// The `?pos:haxe.PosInfos` argument the compiler fills at a call site.
    /// `original` is the expression this replaced, rendered when not elided.
    PosInfos {
        fields: Vec<(PosField, PosValue)>,
        original: ExprId,
    },
    /// Anonymous object literal `{ foo: 1, bar: "x" }`.
    ObjectLiteral {
        fields: Vec<(Box<str>, ExprId)>,
    },
    /// Array / memory access `arr[idx]`.
    ArrayAccess {
        array: ExprId,
        index: ExprId,
        elem_ty: Option<RefType>,
        /// Set for raw `hl.Bytes` memory access (`GetMem`/`GetI8`/...): the
        /// element width/kind accessed.
        bytes_kind: Option<BytesKind>,
    },
    /// An opcode that was not lifted into a higher-level form but still
    /// produces a value (`Assign(local, Unlifted)`); `op_index` indexes
    /// [`hlbc::types::Function::ops`].
    Unlifted {
        op_index: u32,
        dst_type: Option<RefType>,
    },
    /// Address-of `&target`.
    Ref {
        target: ExprId,
    },
    /// `new hl.Ref(value)`.
    RefNew {
        target: ExprId,
    },
    /// Read an `hl.Ref`: `r.get()`.
    RefGet {
        reference: ExprId,
    },
    /// Enum construction `Rgb(255, 255, 0)`.
    EnumConstruct {
        construct: RefEnumConstruct,
        enum_ty: RefType,
        args: Vec<ExprId>,
    },
    /// Index of an enum value.
    EnumIndex {
        value: ExprId,
    },
    /// Field of an enum construct (parameter extraction).
    EnumField {
        value: ExprId,
        name: Box<str>,
        ty: RefType,
        /// Only `EnumField` carries this operand; `SetEnumField` must not
        /// invent it.
        constructor: Option<u32>,
    },
    /// Call to an inline function no longer in the bytecode.
    InlineCall {
        owner: Box<str>,
        name: Box<str>,
        args: Vec<ExprId>,
        ret: RefType,
    },
}

/// The per-function IR: arenas plus the root block and the locals.
#[derive(Debug, Clone, Default)]
pub struct Ir {
    pub stmts: Vec<Stmt>,
    pub exprs: Vec<Expr>,
    pub locals: Vec<Local>,
    /// The function's top-level block.
    pub root: StmtId,
    /// Opaque key the lift cache uses to memoize region lifts; unused by
    /// passes.
    pub lift_cache: std::collections::HashMap<LiftKey, LiftValue>,
    /// Index of the source opcode that produced each statement, indexed by
    /// [`StmtId`]; [`NO_SRC`] when unknown. May be shorter than `stmts`
    /// (statements created by later passes carry none): use
    /// [`Ir::stmt_src_op`].
    pub stmt_src: Vec<u32>,
    /// Like [`Ir::stmt_src`] for expressions; see [`Ir::expr_src_op`].
    pub expr_src: Vec<u32>,
    /// Register-web id of each local (indexed by [`LocalId`], [`NO_SRC`] for
    /// none) when the lifter split its register into webs. Two webs of one
    /// register are separate values that merely shared storage. May be shorter
    /// than `locals`; see [`Ir::local_web`].
    pub local_web: Vec<u32>,
    /// Recovered element type of each erased array parameter, indexed like the
    /// function signature's argument list (receiver included for instance
    /// methods); [`None`] entries stay erased (crashlink
    /// `function_param_elem_types` applied to the IR locals).
    pub param_elem: Vec<Option<RefType>>,
    /// Recovered element types of erased array fields, keyed by
    /// `(class name, field name)` (crashlink `code._global_field_elem_types`).
    pub field_elems: std::collections::HashMap<(Box<str>, Box<str>), RefType>,
    /// Parameter register -> (local holding its value, default expression),
    /// recovered by the default-argument passes (crashlink
    /// `IRFunction.default_args`).
    pub default_args: std::collections::HashMap<u32, (LocalId, ExprId)>,
    /// Recovered Haxe map class name per local bound to a raw map abstract
    /// allocator (crashlink `IRLocal.native_map_class`, kept as a side table
    /// so `Local` stays unchanged).
    pub native_map_class: std::collections::HashMap<LocalId, Box<str>>,
    /// Recovered value type of a map expression (crashlink `IRNew.map_value` /
    /// `IRCast.map_value`): the Haxe annotation `typeargs::value_type` returns
    /// for the destination register of the producing `New`, `ToVirtual`,
    /// `SafeCast` or `UnsafeCast` opcode. Renderers pass it to
    /// `typeargs::refine_map` to write `Map<K,V>` / `new Map<K,V>` where the
    /// erased signature says `Map<Dynamic>` / `Array<Map<Dynamic>>`. Entries
    /// exist only for expressions that carry a value; absent means none.
    pub map_values: std::collections::HashMap<ExprId, Box<str>>,
    /// The function whose declaration makes a method-closure field dispatch
    /// virtually (crashlink `IRField.virtual_dispatch_fun`), set on the field
    /// a `VirtualClosure` opcode produces: the `pindex` proto resolved
    /// against the receiver's static type. Renderers widen the receiver back
    /// to the base class declaring this function. [`RefFun`] rather than the
    /// resolved function object because the IR never stores resolved refs.
    pub virtual_dispatch: std::collections::HashMap<ExprId, RefFun>,
}

/// Sentinel of the side tables [`Ir::stmt_src`], [`Ir::expr_src`] and
/// [`Ir::local_web`]: no value.
pub const NO_SRC: u32 = u32::MAX;

/// Element kind of a raw `hl.Bytes` memory access, mirroring crashlink's
/// `bytes_access_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BytesKind {
    UI8,
    UI16,
    I32,
    F32,
    F64,
}

/// Memoization key for a lifted CFG region (node, stop node, loop context).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LiftKey {
    pub node: Option<u32>,
    pub stop_at: Option<u32>,
    pub loop_ctx: u32,
    pub visited_hash: u64,
}

/// A memoized lift result: the block plus the SSA state to restore.
#[derive(Debug, Clone)]
pub struct LiftValue {
    pub block: StmtId,
    pub locals: Vec<LocalId>,
}

impl Ir {
    pub fn new() -> Self {
        Self::default()
    }

    /// Index of the opcode that produced `stmt`, when the lifter recorded it.
    pub fn stmt_src_op(&self, stmt: StmtId) -> Option<u32> {
        self.stmt_src.get(stmt.0 as usize).copied().filter(|&v| v != NO_SRC)
    }

    /// Record the opcode that produced `stmt`.
    pub fn set_stmt_src_op(&mut self, stmt: StmtId, op: u32) {
        let i = stmt.0 as usize;
        if self.stmt_src.len() <= i {
            self.stmt_src.resize(i + 1, NO_SRC);
        }
        self.stmt_src[i] = op;
    }

    /// Index of the opcode that produced the value `expr`, when recorded.
    pub fn expr_src_op(&self, expr: ExprId) -> Option<u32> {
        self.expr_src.get(expr.0 as usize).copied().filter(|&v| v != NO_SRC)
    }

    /// Record the opcode that produced the value `expr`.
    pub fn set_expr_src_op(&mut self, expr: ExprId, op: u32) {
        let i = expr.0 as usize;
        if self.expr_src.len() <= i {
            self.expr_src.resize(i + 1, NO_SRC);
        }
        self.expr_src[i] = op;
    }

    /// The register web `local` stands for, if its register was split.
    pub fn local_web(&self, local: LocalId) -> Option<u32> {
        self.local_web.get(local.0 as usize).copied().filter(|&v| v != NO_SRC)
    }

    /// Record the register web of `local`.
    pub fn set_local_web(&mut self, local: LocalId, web: u32) {
        let i = local.0 as usize;
        if self.local_web.len() <= i {
            self.local_web.resize(i + 1, NO_SRC);
        }
        self.local_web[i] = web;
    }

    /// Allocate a statement, returning its id.
    pub fn push_stmt(&mut self, stmt: Stmt) -> StmtId {
        self.stmts.push(stmt);
        StmtId(self.stmts.len() as u32 - 1)
    }

    /// Allocate an expression, returning its id.
    pub fn push_expr(&mut self, expr: Expr) -> ExprId {
        self.exprs.push(expr);
        ExprId(self.exprs.len() as u32 - 1)
    }

    /// Allocate a local, returning its id.
    pub fn push_local(&mut self, local: Local) -> LocalId {
        self.locals.push(local);
        LocalId(self.locals.len() as u32 - 1)
    }

    /// Create an empty [`Stmt::Block`] node.
    pub fn empty_block(&mut self) -> StmtId {
        self.push_stmt(Stmt::Block(Vec::new()))
    }

    /// The statement list of a `Stmt::Block`; panics if `id` is not a block.
    pub fn block_mut(&mut self, id: StmtId) -> &mut Vec<StmtId> {
        match &mut self.stmts[id.0 as usize] {
            Stmt::Block(list) => list,
            other => panic!("block_mut on non-block statement {other:?}"),
        }
    }

    /// The statement list of a `Stmt::Block`; panics if `id` is not a block.
    pub fn block(&self, id: StmtId) -> &[StmtId] {
        match &self.stmts[id.0 as usize] {
            Stmt::Block(list) => list,
            other => panic!("block on non-block statement {other:?}"),
        }
    }

    /// Invert a boolean condition in place, mirroring `IRBoolExpr.invert()`:
    ///
    /// * Ordered comparisons on float operands keep an explicit negation
    ///   (`not <`) instead of swapping to the complement, so NaN behavior
    ///   survives.
    /// * Unsigned comparisons flip between their two forms.
    /// * `and`/`or` invert through De Morgan (self-inverse).
    /// * Anything else either flips to its natural complement or is wrapped
    ///   in a `Bool(Not)` node, never fails.
    ///
    /// `is_float` tells whether an operand expression has a float type (the IR
    /// itself carries no type information). Returns `false` and leaves the
    /// expression untouched if it is not an [`Expr::Bool`] that can be
    /// inverted structurally; callers then wrap it with [`Ir::wrap_not`].
    pub fn invert_cond(&mut self, id: ExprId, is_float: &dyn Fn(&Ir, ExprId) -> bool) -> bool {
        use BoolOp::*;
        let Expr::Bool { op, left, right } = self.exprs[id.0 as usize].clone() else {
            return false;
        };
        let new_op = match op {
            NotLt => Lt,
            NotLte => Lte,
            NotGt => Gt,
            NotGte => Gte,
            ULt => UGte,
            UGte => ULt,
            Lt | Lte | Gt | Gte => {
                let floaty = [left, right].into_iter().flatten().any(|e| is_float(self, e));
                match (op, floaty) {
                    (Lt, true) => NotGte,
                    (Lte, true) => NotGt,
                    (Gt, true) => NotLte,
                    (Gte, true) => NotLt,
                    (Lt, false) => Gte,
                    (Lte, false) => Gt,
                    (Gt, false) => Lte,
                    _ => Lt,
                }
            }
            Eq => Neq,
            Neq => Eq,
            IsNull => IsNotNull,
            IsNotNull => IsNull,
            IsTrue => IsFalse,
            IsFalse => IsTrue,
            True => False,
            False => True,
            Not => return false,
            And | Or => {
                // De Morgan; both sides must invert structurally.
                let (Some(l), Some(r)) = (left, right) else {
                    return false;
                };
                if !self.invert_cond(l, is_float) {
                    return false;
                }
                if !self.invert_cond(r, is_float) {
                    // Undo the left side (inversion is an involution).
                    self.invert_cond(l, is_float);
                    return false;
                }
                if op == And {
                    Or
                } else {
                    And
                }
            }
        };
        if let Expr::Bool { op, .. } = &mut self.exprs[id.0 as usize] {
            *op = new_op;
        }
        true
    }

    /// Wrap a condition in boolean negation (creating `Bool(Not)`).
    pub fn wrap_not(&mut self, id: ExprId) -> ExprId {
        self.push_expr(Expr::Bool {
            op: BoolOp::Not,
            left: Some(id),
            right: None,
        })
    }

    /// Direct child statements of a statement (nested blocks, loop bodies,
    /// switch cases, try/catch bodies...), in source order.
    pub fn child_stmts(&self, id: StmtId) -> Vec<StmtId> {
        match &self.stmts[id.0 as usize] {
            Stmt::Block(list) => list.clone(),
            Stmt::Assign { .. }
            | Stmt::Break
            | Stmt::Continue { .. }
            | Stmt::Return { .. }
            | Stmt::Throw { .. }
            | Stmt::Trace { .. }
            | Stmt::RefSet { .. }
            | Stmt::NativeStub { .. }
            | Stmt::Expr { .. }
            | Stmt::Unlifted { .. } => Vec::new(),
            Stmt::Conditional {
                then_blk, else_blk, ..
            } => vec![*then_blk, *else_blk],
            Stmt::While { body, .. } => vec![*body],
            Stmt::PrimitiveLoop { cond, body } => vec![*cond, *body],
            Stmt::ForEach { body, .. } => vec![*body],
            Stmt::IntRange { body, .. } => vec![*body],
            Stmt::TryCatch {
                try_blk,
                catch_blk,
                extra_catches,
                ..
            } => {
                let mut out = vec![*try_blk, *catch_blk];
                out.extend(extra_catches.iter().map(|(_, blk)| *blk));
                out
            }
            Stmt::Switch {
                cases, default, ..
            } => {
                let mut out: Vec<StmtId> = cases.iter().map(|(_, blk)| *blk).collect();
                out.push(*default);
                out
            }
        }
    }

    /// Direct child expressions of a statement, in evaluation order.
    pub fn child_exprs(&self, id: StmtId) -> Vec<ExprId> {
        match &self.stmts[id.0 as usize] {
            Stmt::Block(_) | Stmt::Break | Stmt::Continue { .. } => Vec::new(),
            Stmt::Assign { target, value } => vec![*target, *value],
            Stmt::Conditional { cond, .. } | Stmt::While { cond, .. } => vec![*cond],
            Stmt::PrimitiveLoop { .. } => Vec::new(),
            Stmt::ForEach { array, .. } => vec![*array],
            Stmt::IntRange { start, end, .. } => vec![*start, *end],
            Stmt::Return { value } => value.iter().copied().collect(),
            Stmt::Throw { value } => vec![*value],
            Stmt::Trace {
                msg, extra_args, ..
            } => {
                let mut out = vec![*msg];
                out.extend_from_slice(extra_args);
                out
            }
            Stmt::TryCatch { .. } => Vec::new(),
            Stmt::Switch { value, .. } => vec![*value],
            Stmt::RefSet { reference, value } => vec![*reference, *value],
            Stmt::Expr { expr } => vec![*expr],
            Stmt::NativeStub { .. } | Stmt::Unlifted { .. } => Vec::new(),
        }
    }

    /// Direct child expressions of an expression, in evaluation order.
    pub fn child_expr_exprs(&self, id: ExprId) -> Vec<ExprId> {
        match &self.exprs[id.0 as usize] {
            Expr::Local { .. }
            | Expr::Const { .. }
            | Expr::NativeMapNew { .. } => Vec::new(),
            Expr::PosInfos { original, .. } => vec![*original],
            Expr::Arithmetic { left, right, .. } => vec![*left, *right],
            Expr::Neg { expr }
            | Expr::Not { expr }
            | Expr::TypeOf { expr, .. }
            | Expr::TypeKind { expr, .. } => vec![*expr],
            Expr::StringConvert { value } | Expr::EnumIndex { value } => vec![*value],
            Expr::Ref { target } | Expr::RefNew { target } => vec![*target],
            Expr::RefGet { reference } => vec![*reference],
            Expr::Bool { left, right, .. } => {
                let mut out = Vec::with_capacity(2);
                if let Some(l) = left {
                    out.push(*l);
                }
                if let Some(r) = right {
                    out.push(*r);
                }
                out
            }
            Expr::Store { target, value } => vec![*target, *value],
            Expr::PostIncrement { target, .. } => vec![*target],
            Expr::Call { target, args, .. } => {
                let mut out = Vec::with_capacity(1 + args.len());
                if let Some(t) = target {
                    out.push(*t);
                }
                out.extend_from_slice(args);
                out
            }
            Expr::PrimitiveJump { .. } => Vec::new(),
            Expr::Field { target, .. } => vec![*target],
            Expr::BoundClosure { obj, .. } => vec![*obj],
            Expr::New { args, .. } => args.clone(),
            Expr::NativeArrayNew { size, .. } | Expr::BytesNew { size, .. } => vec![*size],
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
                ..
            } => vec![*cond, *then_expr, *else_expr],
            Expr::NullCoalesce { value, default, .. } => vec![*value, *default],
            Expr::Cast { expr, .. } => vec![*expr],
            Expr::ClassCast { value, class_ref } | Expr::Downcast { value, class_ref } => {
                vec![*value, *class_ref]
            }
            Expr::ArrayLiteral { elements, .. } => elements.clone(),
            Expr::ObjectLiteral { fields, .. } => fields.iter().map(|(_, e)| *e).collect(),
            Expr::ArrayAccess { array, index, .. } => vec![*array, *index],
            Expr::EnumConstruct { args, .. } => args.clone(),
            Expr::EnumField { value, .. } => vec![*value],
            Expr::InlineCall { args, .. } => args.clone(),
            Expr::Unlifted { .. } => Vec::new(),
        }
    }
}

impl Index<StmtId> for Ir {
    type Output = Stmt;
    fn index(&self, id: StmtId) -> &Stmt {
        &self.stmts[id.0 as usize]
    }
}
impl Index<ExprId> for Ir {
    type Output = Expr;
    fn index(&self, id: ExprId) -> &Expr {
        &self.exprs[id.0 as usize]
    }
}
impl Index<LocalId> for Ir {
    type Output = Local;
    fn index(&self, id: LocalId) -> &Local {
        &self.locals[id.0 as usize]
    }
}
