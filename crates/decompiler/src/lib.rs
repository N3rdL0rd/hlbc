//! The decompiler used to get haxe sources back from the bytecode definitions.
//!
//! Pipeline: [`cfg`] builds a control-flow graph, [`lift`] lifts it into the
//! arena [`ir::Ir`], [`opt`] runs the ordered optimizer pipeline, and
//! [`render`] prints Haxe-like source. The public entry points are
//! [`decompile_function`] and [`decompile_class`].

use std::fmt::Display;

use hlbc::types::{Function, RefType, TypeObj};
use hlbc::Resolve;
use rayon::prelude::*;
use hlbc::Bytecode;

pub mod cfg;
pub mod fmt;
pub mod ir;
pub mod lift;
pub mod opt;
pub mod recovery;
pub mod render;
pub mod typeargs;

use render::{decompile_class_text, decompile_function_text};

/// A decompiled function, already rendered to Haxe-like source.
pub struct Method {
    /// Bare function name.
    pub name: String,
    text: String,
}

impl Method {
    /// The rendered source, as [`Display`] for API compatibility with the
    /// previous AST-based decompiler.
    pub fn display<'a>(
        &'a self,
        _code: &'a Bytecode,
        _opts: &'a fmt::FormatOptions,
    ) -> impl Display + 'a {
        &self.text
    }
}

/// A decompiled class, already rendered to Haxe-like source.
pub struct Class {
    /// Bare class name.
    pub name: String,
    text: String,
}

impl Class {
    /// The rendered source, as [`Display`] for API compatibility with the
    /// previous AST-based decompiler.
    pub fn display<'a>(
        &'a self,
        _code: &'a Bytecode,
        _opts: &'a fmt::FormatOptions,
    ) -> impl Display + 'a {
        &self.text
    }
}

/// Decompile a single function to rendered Haxe-like source.
pub fn decompile_function(code: &Bytecode, f: &Function) -> Method {
    Method {
        name: f.name(code).to_string(),
        text: decompile_function_text(code, f),
    }
}

/// Decompile a class (fields and methods) to rendered Haxe-like source.
pub fn decompile_class(code: &Bytecode, obj: &TypeObj) -> Class {
    Class {
        name: obj.name(code).to_string(),
        text: decompile_class_text(code, obj),
    }
}

/// Decompile an enum (`Type::Enum`) to rendered Haxe-like source.
///
/// `ty` is the type-table index of the enum (`code.types` position); named
/// enums render `enum Name { ... }`, anonymous capture contexts render
/// `enum __ClosureCtx_{i} { ... }`.
pub fn decompile_enum(code: &Bytecode, ty: RefType) -> Class {
    let name = match &code.types[ty.0] {
        hlbc::types::Type::Enum { name, .. } if name.0 != 0 => code.get(*name).to_string(),
        hlbc::types::Type::Enum { .. } => format!("__ClosureCtx_{}", ty.0),
        _ => String::new(),
    };
    Class {
        name,
        text: render::class::decompile_enum_text(code, ty),
    }
}

/// Decompile every function in `code`, in `code.functions` order.
///
/// Runs the per-function pipelines in parallel across rayon worker threads.
/// Each function is decompiled independently against the shared immutable
/// `code`, so the result is identical to calling [`decompile_function`] for
/// each entry in order. Per-thread caches (type analyses, inline indexes)
/// are built once per thread and reused across that thread's functions.
pub fn decompile_all_functions(code: &Bytecode) -> Vec<Method> {
    code.functions
        .par_iter()
        .map(|f| decompile_function(code, f))
        .collect()
}

/// Decompile every class/object/struct and enum type in `code`, in
/// `code.types` order.
///
/// Runs the per-class pipelines in parallel; see [`decompile_all_functions`]
/// for determinism and caching notes. `Type::Enum` entries (including
/// anonymous capture contexts, emitted as `__ClosureCtx_{i}`) are rendered
/// by [`decompile_enum`].
pub fn decompile_all_classes(code: &Bytecode) -> Vec<Class> {
    enum ClassKind<'a> {
        Obj(&'a TypeObj),
        Enum(RefType),
    }
    let kinds: Vec<ClassKind> = code
        .types
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            if let Some(o) = t.get_type_obj() {
                Some(ClassKind::Obj(o))
            } else if matches!(t, hlbc::types::Type::Enum { .. }) {
                Some(ClassKind::Enum(RefType(i)))
            } else {
                None
            }
        })
        .collect();
    kinds
        .par_iter()
        .map(|k| match k {
            ClassKind::Obj(o) => decompile_class(code, o),
            ClassKind::Enum(ty) => decompile_enum(code, *ty),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::hint::black_box;

    use hlbc::Bytecode;

    use crate::{decompile_class, decompile_function};

    #[test]
    fn decomp_fn_all() {
        for entry in fs::read_dir("../../data").unwrap() {
            let path = entry.unwrap().path();
            if let Some(ext) = path.extension() {
                if ext == "hl" {
                    let code = Bytecode::from_file(&path).unwrap();
                    for f in &code.functions {
                        black_box(decompile_function(&code, f));
                    }
                }
            }
        }
    }

    #[test]
    fn decomp_class_all() {
        for entry in fs::read_dir("../../data").unwrap() {
            let path = entry.unwrap().path();
            if let Some(ext) = path.extension() {
                if ext == "hl" {
                    let code = Bytecode::from_file(&path).unwrap();
                    for t in code.types.iter().filter_map(|t| t.get_type_obj()) {
                        black_box(decompile_class(&code, t));
                    }
                }
            }
        }
    }
}
