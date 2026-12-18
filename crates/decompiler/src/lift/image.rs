//! Image-wide lookup tables the lifter needs for every function, built once
//! per [`Bytecode`].

use std::collections::{HashMap, HashSet};

use hlbc::opcodes::Opcode;
use hlbc::types::{RefEnumConstruct, RefFun, RefString, RefType, Type};
use hlbc::Bytecode;

/// The class a function belongs to, and its name there.
#[derive(Debug, Clone, Copy)]
struct Member {
    owner: RefType,
    name: RefString,
}

/// Per-image data shared by the lifts of all of its functions.
///
/// Building it scans every opcode of the image (to recover which global holds
/// which parameterless enum constructor) and every class (to map function
/// indices to their method / bound-field names), so bulk callers must build it
/// **once** with [`ImageIndex::build`] and pass it to
/// [`lift_with`](super::lift_with).
#[derive(Debug)]
pub struct ImageIndex {
    /// Global index -> (constructor, enum type) of parameterless enum constants.
    enum_globals: Vec<Option<(RefEnumConstruct, RefType)>>,
    /// Function index -> method slot (`protos`).
    protos: HashMap<usize, Member>,
    /// Function index -> bound field slot (`bindings`, i.e. static functions).
    bound: HashMap<usize, Member>,
    /// First segments of qualified type paths: a local can't share their name.
    package_roots: HashSet<Box<str>>,
    /// The Int / Float primitive type indices.
    pub(super) i32_ty: RefType,
    pub(super) f64_ty: RefType,
}

/// Alias kept for the name used by the lifter contract: the enum-global map is
/// the main (and costliest) part of the [`ImageIndex`].
pub type EnumGlobals = ImageIndex;

/// Index `code.strings`, tolerating the empty-name index.
pub(super) fn str_of(code: &Bytecode, s: RefString) -> &str {
    code.strings.get(s.0).map(|s| &**s).unwrap_or("")
}

impl ImageIndex {
    /// Scan `code` once and build the tables.
    pub fn build(code: &Bytecode) -> ImageIndex {
        let mut protos = HashMap::new();
        let mut bound = HashMap::new();
        let mut package_roots: HashSet<Box<str>> = HashSet::new();
        // Enum type index -> globals of that type.
        let mut enum_by_type: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut is_enum_global = vec![false; code.globals.len()];
        for (gi, gt) in code.globals.iter().enumerate() {
            if matches!(code.types[gt.0], Type::Enum { .. }) {
                is_enum_global[gi] = true;
                match enum_by_type.iter_mut().find(|(t, _)| *t == gt.0) {
                    Some((_, list)) => list.push(gi),
                    None => enum_by_type.push((gt.0, vec![gi])),
                }
            }
        }
        let (mut i32_ty, mut f64_ty) = (None, None);
        for (ti, ty) in code.types.iter().enumerate() {
            match ty {
                Type::I32 if i32_ty.is_none() => i32_ty = Some(RefType(ti)),
                Type::F64 if f64_ty.is_none() => f64_ty = Some(RefType(ti)),
                Type::Enum { name, .. } if name.0 != 0 => add_root(&mut package_roots, str_of(code, *name)),
                _ => {}
            }
            if let Some(obj) = ty.get_type_obj() {
                let owner = RefType(ti);
                for proto in &obj.protos {
                    protos.insert(
                        proto.findex.0,
                        Member {
                            owner,
                            name: proto.name,
                        },
                    );
                }
                for (field, fun) in &obj.bindings {
                    if let Some(f) = obj.fields.get(field.0) {
                        bound.insert(
                            fun.0,
                            Member {
                                owner,
                                name: f.name,
                            },
                        );
                    }
                }
                if obj.name.0 != 0 {
                    add_root(&mut package_roots, str_of(code, obj.name));
                }
            }
        }

        // Pass 1: trace the `__evalues__[N]` initializer pattern
        // (`Int n; GetArray evalues, n; SetGlobal g`) in every function.
        let mut enum_globals: Vec<Option<(RefEnumConstruct, RefType)>> = vec![None; code.globals.len()];
        let mut resolved = vec![false; code.globals.len()];
        let mut int_val: Vec<Option<i32>> = Vec::new();
        let mut arr_idx: Vec<Option<i32>> = Vec::new();
        if is_enum_global.iter().any(|&b| b) {
            for func in &code.functions {
                if func.ops.is_empty() {
                    continue;
                }
                int_val.clear();
                int_val.resize(func.regs.len(), None);
                arr_idx.clear();
                arr_idx.resize(func.regs.len(), None);
                for op in &func.ops {
                    match op {
                        Opcode::Int { dst, ptr } => {
                            if let (Some(slot), Some(v)) = (int_val.get_mut(dst.0 as usize), code.ints.get(ptr.0)) {
                                *slot = Some(*v);
                            }
                        }
                        Opcode::GetArray { dst, index, .. } => {
                            if let Some(Some(v)) = int_val.get(index.0 as usize).copied() {
                                if let Some(slot) = arr_idx.get_mut(dst.0 as usize) {
                                    *slot = Some(v);
                                }
                            }
                        }
                        Opcode::SafeCast { dst, src }
                        | Opcode::UnsafeCast { dst, src }
                        | Opcode::Mov { dst, src } => {
                            if let Some(Some(v)) = arr_idx.get(src.0 as usize).copied() {
                                if let Some(slot) = arr_idx.get_mut(dst.0 as usize) {
                                    *slot = Some(v);
                                }
                            }
                        }
                        Opcode::SetGlobal { global, src } => {
                            let gi = global.0;
                            if gi < is_enum_global.len() && is_enum_global[gi] {
                                if let Some(Some(ci)) = arr_idx.get(src.0 as usize).copied() {
                                    let gt = code.globals[gi];
                                    if let Type::Enum { constructs, .. } = &code.types[gt.0] {
                                        if ci >= 0 && (ci as usize) < constructs.len() {
                                            enum_globals[gi] = Some((RefEnumConstruct(ci as usize), gt));
                                            resolved[gi] = true;
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        // Pass 2: declaration-order guess for what the trace didn't cover.
        for (ti, globals) in &enum_by_type {
            let Type::Enum { constructs, .. } = &code.types[*ti] else {
                continue;
            };
            let mut remaining: Vec<usize> = globals.iter().copied().filter(|&g| !resolved[g]).collect();
            if remaining.is_empty() {
                continue;
            }
            remaining.sort_unstable();
            let used: Vec<usize> = globals
                .iter()
                .filter_map(|&g| enum_globals[g].map(|(c, _)| c.0))
                .collect();
            let free = constructs
                .iter()
                .enumerate()
                .filter(|(i, c)| c.params.is_empty() && !used.contains(i))
                .map(|(i, _)| i);
            for (g, c) in remaining.into_iter().zip(free) {
                enum_globals[g] = Some((RefEnumConstruct(c), code.globals[g]));
            }
        }

        ImageIndex {
            enum_globals,
            protos,
            bound,
            package_roots,
            i32_ty: i32_ty.unwrap_or(RefType(3)),
            f64_ty: f64_ty.unwrap_or(RefType(6)),
        }
    }

    /// The parameterless enum constructor held by global `global`, if any.
    pub fn enum_global(&self, global: usize) -> Option<(RefEnumConstruct, RefType)> {
        self.enum_globals.get(global).copied().flatten()
    }

    /// Whether `fun` is bound as a method (prototype) on a class.
    pub(super) fn is_proto(&self, fun: RefFun) -> bool {
        self.protos.contains_key(&fun.0)
    }

    /// Whether `fun` is a static function bound to a class field.
    pub(super) fn is_bound(&self, fun: RefFun) -> bool {
        self.bound.contains_key(&fun.0)
    }

    /// The method or bound-field name of `fun`, as in crashlink's
    /// `partial_func_name` (without its natives fallback).
    pub(super) fn member_name(&self, fun: RefFun) -> Option<RefString> {
        self.protos
            .get(&fun.0)
            .or_else(|| self.bound.get(&fun.0))
            .map(|m| m.name)
    }

    /// The class a function is a member of.
    pub(super) fn member_owner(&self, fun: RefFun) -> Option<RefType> {
        self.protos
            .get(&fun.0)
            .or_else(|| self.bound.get(&fun.0))
            .map(|m| m.owner)
    }

    /// Whether `name` is the first segment of some qualified type path.
    pub(super) fn is_package_root(&self, name: &str) -> bool {
        self.package_roots.contains(name)
    }
}

fn add_root(roots: &mut HashSet<Box<str>>, full: &str) {
    if full.contains('.') {
        let root = full.trim_start_matches('$').split('.').next().unwrap_or("");
        roots.insert(root.into());
    }
}
