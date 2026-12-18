//! Lifting of HashLink function bytecode into the arena [`Ir`].
//!
//! Port of the first stage of crashlink's `decomp/function.py` (`IRFunction`
//! up to, not including, the optimizer passes): name the registers' locals,
//! split them into webs, then walk the control flow graph ([`CfGraph`]) and
//! lift each region into structured statements (`if`, loops, `switch`,
//! `try`/`catch`, `break`/`continue`).
//!
//! The entry points are [`lift`] and [`lift_with`]. Bulk callers should build
//! the image-wide [`ImageIndex`] (alias [`EnumGlobals`]) once and use
//! [`lift_with`].

mod clone;
mod flow;
mod image;
mod live;
mod names;
mod ops;
mod opinfo;
mod util;

use std::collections::HashMap;

use hlbc::opcodes::Opcode;
use hlbc::types::{Function, RefField, Type};
use hlbc::Bytecode;

use crate::cfg::{CfGraph, NodeId};
use crate::ir::{Ir, Local, LocalFlags, LocalId, Stmt, StmtId};

pub use image::{EnumGlobals, ImageIndex};
use image::str_of;
use names::Names;
use util::Bits;

/// `Expr::Field::field` of a field that has no slot in an object's field
/// table: `length` of an array, a dynamic `DynGet`/`DynSet` access, or the
/// method named by an anonymous `InstanceClosure`. Method calls and virtual
/// closures instead carry the vtable (`pindex`) / virtual field index.
pub const NO_FIELD: RefField = RefField(usize::MAX);

/// Lift `func` into an [`Ir`], building the image index on the spot.
///
/// Building the [`ImageIndex`] scans the whole image: when lifting many
/// functions of one [`Bytecode`], build it once and call [`lift_with`].
pub fn lift(code: &Bytecode, func: &Function) -> Ir {
    lift_with(code, func, &ImageIndex::build(code))
}

/// Lift `func` into an [`Ir`] using a prebuilt image index.
///
/// The returned IR has [`Ir::root`] set; [`Ir::locals`] holds every local,
/// including the ones created by splitting (a local superseded by a later
/// split stays, referenced by the statements that use it). A function without
/// ops lifts to an empty root block.
pub fn lift_with(code: &Bytecode, func: &Function, image: &ImageIndex) -> Ir {
    let cfg = CfGraph::build(func);
    // Region lifting recurses once per nested block; give big functions room.
    if cfg.nodes().len() > 150 {
        let run = |cfg: CfGraph| Lifter::new(code, func, image, cfg).run();
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn_scoped(s, move || run(cfg))
                .expect("spawn lifter thread")
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e))
        })
    } else {
        Lifter::new(code, func, image, cfg).run()
    }
}

/// A loop being lifted: its header, member blocks and normal exit.
struct LoopCtx {
    pub header: NodeId,
    pub nodes: Bits,
    pub exit: Option<NodeId>,
}

/// Key of the region memo: the incoming register state is part of it.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    node: u32,
    stop_at: u32,
    loop_ctx: u32,
    locals: Box<[u32]>,
    new_defined: Bits,
    implicit_header: bool,
}

/// A memoized region: the block (valid up to `len` top-level statements,
/// later appends are the caller's register joins) and the outgoing state.
struct CacheVal {
    block: StmtId,
    len: usize,
    locals: Vec<LocalId>,
    new_defined: Bits,
}

/// The lifter state for one function.
struct Lifter<'a> {
    pub code: &'a Bytecode,
    pub func: &'a Function,
    pub img: &'a ImageIndex,
    pub cfg: CfGraph,
    pub ir: Ir,
    pub ops: &'a [Opcode],
    pub nregs: usize,
    /// Name of the class the function belongs to (`"<none>"` if none).
    pub owner: String,
    /// The local each register currently holds.
    pub cur: Vec<LocalId>,
    /// Registers an allocation (`New`) already defined on this path.
    pub new_defined: Bits,
    /// The register the current op writes and the local it held before the
    /// op's debug-name split: operands read the pre-op local.
    pub snap_reg: u32,
    pub snap_local: LocalId,
    pub versions: Vec<u32>,
    pub is_void: Vec<bool>,
    pub names: Names,
    // liveness (live.rs)
    pub live: Option<Vec<u64>>,
    // flow (flow.rs)
    pub loops: Vec<LoopCtx>,
    pub bounded: Vec<i32>,
    pub cache: HashMap<CacheKey, CacheVal>,
    pub trap_depth: u32,
    pub loop_pdoms: HashMap<NodeId, flow::LoopPdom>,
    pub entries: Option<Vec<Vec<NodeId>>>,
    pub inlined: Bits,
    pub bfs: [flow::Bfs; 2],
}

impl<'a> Lifter<'a> {
    fn new(code: &'a Bytecode, func: &'a Function, img: &'a ImageIndex, cfg: CfGraph) -> Self {
        let nregs = func.regs.len();
        let nn = cfg.nodes().len();
        let owner = match img.member_owner(func.findex) {
            Some(t) => match code.types[t.0].get_type_obj() {
                Some(o) => str_of(code, o.name).to_string(),
                None => "<none>".to_string(),
            },
            None => "<none>".to_string(),
        };
        Lifter {
            code,
            func,
            img,
            cfg,
            ir: Ir::new(),
            ops: &func.ops,
            nregs,
            owner,
            cur: Vec::with_capacity(nregs),
            new_defined: Bits::new(nregs),
            snap_reg: u32::MAX,
            snap_local: LocalId(0),
            versions: vec![0; nregs],
            is_void: func
                .regs
                .iter()
                .map(|r| matches!(code.types[r.0], Type::Void))
                .collect(),
            names: Names::default(),
            live: None,
            loops: Vec::new(),
            bounded: Vec::new(),
            cache: HashMap::new(),
            trap_depth: 0,
            loop_pdoms: HashMap::new(),
            entries: None,
            inlined: Bits::new(nn),
            bfs: [flow::Bfs::new(nn), flow::Bfs::new(nn)],
        }
    }

    fn run(mut self) -> Ir {
        for i in 0..self.nregs {
            let id = self.ir.push_local(Local {
                name: format!("var{i}").into(),
                debug_name: None,
                reg: i as u32,
                version: 0,
                ty: self.func.regs[i],
                defining_op: None,
                flags: LocalFlags::default(),
                array_elem: None,
                native_elem: None,
            });
            self.versions[i] = 1;
            self.cur.push(id);
        }
        self.index_ops();
        self.build_assign_map();
        self.name_locals();
        self.build_webs();
        let root = match self.cfg.entry() {
            Some(entry) => {
                let mut visited = Bits::new(self.cfg.nodes().len());
                self.lift_block(Some(entry), &mut visited, None, None, false)
            }
            None => self.ir.empty_block(),
        };
        self.ir.root = root;
        self.ir
    }

    /// The type of register `r`.
    pub(crate) fn reg_ty(&self, r: u32) -> hlbc::types::RefType {
        self.func.regs[r as usize]
    }

    /// Whether `a` and `b` are the same local by crashlink's identity: name
    /// and register type.
    pub(crate) fn same_local(&self, a: LocalId, b: LocalId) -> bool {
        if a == b {
            return true;
        }
        let (la, lb) = (&self.ir.locals[a.0 as usize], &self.ir.locals[b.0 as usize]);
        la.name == lb.name && la.ty == lb.ty
    }

    /// A fresh empty block statement.
    pub(crate) fn new_block(&mut self, list: Vec<StmtId>) -> StmtId {
        self.ir.push_stmt(Stmt::Block(list))
    }
}
