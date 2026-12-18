//! IR → Haxe-like source renderer, ported from crashlink's `pseudo/` package.
//!
//! Submodules own one concern each:
//! - [`expr`]: expression rendering with precedence-aware parenthesization.
//! - [`stmt`]: statement/block rendering, indentation, control flow.
//! - [`calls`]: call-site rendering (argument lists, `?pos` elision, closures).
//! - [`types`]: type-name rendering (`Int`, `Array<E>`, `Map<K,V>`, ...).
//! - [`class`]: class/enum/member rendering and class-level recovery hooks.
//! - [`locals`]: local declaration merging and naming.
//!
//! The public entry points are [`decompile_function_text`] and
//! [`decompile_class_text`]; `lib.rs` wraps them in [`crate::Method`] /
//! [`crate::Class`].

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use hlbc::types::{Function, RefType, Type, TypeObj};
use hlbc::Bytecode;

use crate::ir::{Ir, LocalId, StmtId};
use crate::lift::{lift_with, ImageIndex};
use crate::opt::util::TypeTable;
use crate::recovery::{self, ImageInfo};

pub mod calls;
pub mod class;
pub mod expr;
pub mod locals;
pub mod stmt;
pub mod types;

/// Per-function declared-type facts, populated by the declaration planner
/// ([`locals`] / [`stmt`]) and read by the expression and call renderers to
/// decide where casts are needed — the hlbc analogue of the attributes
/// crashlink's `pseudo/render.py` hangs on `IRFunction`
/// (`_local_types`, `_erased_params`, `_erased_map_params`,
/// `_generic_array_params`, `_dynamic_names`, `_declared_dynamic`,
/// `_free_return`, `_map_values`).
///
/// # Contract
///
/// * Keys are [`LocalId`]s (SSA identity), not names: two locals can share a
///   debug name, and a name is only for display. crashlink merged by name;
///   our lifter already split those cases, so keying by `LocalId` is exact.
/// * `local_types` holds the Haxe annotation each local is *declared* with
///   (what `var x: T` says), produced by [`types::type_name`] plus the
///   array/map refinements from [`crate::typeargs`]. It is filled while
///   planning declarations and read everywhere a value's declared type
///   decides a cast (`Array<Dynamic>` element reads, `for...in` sources,
///   erased-map `get` results, ...).
/// * `erased_params`/`erased_map_params`/`generic_array_params` are the
///   parameter locals whose *signature* types are erased (`Array<Dynamic>`,
///   a `haxe.ds` map with a `Dynamic` value, `Array<Tn>` of a function type
///   variable). They mark values that must be cast at use sites because the
///   declaration cannot express the recovered element/value type.
/// * `dynamic_names` are locals whose *runtime* values are `Dynamic` at the
///   point of use even though a static type is known (elements of erased
///   arrays, `Map.get` results, ...). `declared_dynamic` are locals whose
///   declaration itself is `Dynamic`.
/// * `map_values` is the recovered `haxe.ds` map value annotation per local
///   (crashlink `_tag_map_allocations`/`_map_values_stored`), used to refine
///   `new Map`/`Map.copy` renderings; `None` means "recovered nothing".
/// * `free_return` is crashlink `_free_return`: the function returns a type
///   variable no parameter carries, so returned values get an explicit cast.
#[derive(Debug, Default)]
pub struct DeclaredTypes {
    /// `LocalId` -> declared Haxe annotation (crashlink `_local_types`).
    pub local_types: HashMap<LocalId, String>,
    /// Parameters declared `Array<Dynamic>` (crashlink `_erased_params`).
    pub erased_params: HashSet<LocalId>,
    /// Parameters declared with an erased `haxe.ds` map type
    /// (crashlink `_erased_map_params`).
    pub erased_map_params: HashSet<LocalId>,
    /// Parameters declared `Array<Tn>` of a function type variable
    /// (crashlink `_generic_array_params`).
    pub generic_array_params: HashSet<LocalId>,
    /// Locals whose values are `Dynamic` at use sites
    /// (crashlink `_dynamic_names`).
    pub dynamic_names: HashSet<LocalId>,
    /// Locals declared `Dynamic` (crashlink `_declared_dynamic`).
    pub declared_dynamic: HashSet<LocalId>,
    /// Recovered map value annotation per local (crashlink `_map_values` /
    /// `_tag_map_allocations`); `None` = no evidence.
    pub map_values: HashMap<LocalId, Option<String>>,
    /// The function returns a type variable no parameter has
    /// (crashlink `_free_return`).
    pub free_return: bool,
}

/// Shared rendering context: the image plus the per-function IR.
pub struct Ctx<'a> {
    pub code: &'a Bytecode,
    /// The function being rendered (for signature, assigns, debug info).
    pub func: &'a Function,
    /// The optimized IR.
    pub ir: &'a Ir,
    /// Well-known type indices.
    pub tt: TypeTable,
    /// Declared-type facts for this function (see [`DeclaredTypes`]). Filled
    /// by the declaration planner during rendering; empty until then.
    pub declared: DeclaredTypes,
    /// Lazily-resolved per-image recovery tables
    /// ([`recovery::image`]: abstracts, interfaces, `Type.initClass`
    /// registration, `@:` metadata, interface-typed-value analysis). The
    /// global cache in [`recovery`] already computes each image once; this
    /// cell only avoids paying for it on functions that never consult it.
    recovery: OnceCell<Arc<ImageInfo>>,
}

impl<'a> Ctx<'a> {
    pub fn new(code: &'a Bytecode, func: &'a Function, ir: &'a Ir, tt: TypeTable) -> Self {
        Ctx {
            code,
            func,
            ir,
            tt,
            declared: DeclaredTypes::default(),
            recovery: OnceCell::new(),
        }
    }

    /// Resolved type of a register type index.
    #[inline]
    pub fn ty(&self, t: RefType) -> &'a Type {
        &self.code.types[t.0]
    }

    /// The image's recovered class/interface/abstract/metadata tables —
    /// crashlink's `recovery.{abstracts,typeinit,interfaces,metadata}`
    /// port. Computed once per [`Bytecode`] (globally cached in
    /// [`recovery`]); the first call on this context pays for it.
    ///
    /// Use the free functions in [`crate::recovery`] for lookups:
    /// [`recovery::class_info`], [`recovery::interface_impls`],
    /// [`recovery::interface_of_virtual`], [`recovery::local_interface`],
    /// [`recovery::metadata_for_class`], ...
    pub fn recovery(&self) -> &ImageInfo {
        self.recovery
            .get_or_init(|| recovery::image(self.code))
            .as_ref()
    }
}

/// Output buffer with indentation tracking.
pub struct Out {
    pub buf: String,
    indent: usize,
}

impl Out {
    pub fn new() -> Self {
        Out {
            buf: String::with_capacity(4096),
            indent: 0,
        }
    }

    #[inline]
    pub fn indent(&mut self) {
        self.indent += 1;
    }
    #[inline]
    pub fn dedent(&mut self) {
        self.indent = self.indent.saturating_sub(1);
    }

    /// Write a line at the current indent.
    #[inline]
    pub fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.buf.push_str("    ");
        }
        self.buf.push_str(s);
        self.buf.push('\n');
    }

    /// Write raw text (no indent, no newline) — for expression fragments.
    #[inline]
    pub fn raw(&mut self, s: &str) {
        self.buf.push_str(s);
    }

    /// Write formatted text.
    #[inline]
    pub fn write(&mut self, args: std::fmt::Arguments<'_>) {
        let _ = self.buf.write_fmt(args);
    }
}

/// Render a whole function to source text: signature + body.
/// Called by [`decompile_function_text`]; also usable standalone when the
/// caller already has an [`Ir`].
pub fn render_function(ctx: &Ctx, ir: &Ir) -> String {
    let mut out = Out::new();
    stmt::render_function(ctx, ir, &mut out);
    out.buf
}

/// Lift + optimize + render one function. Builds fresh image caches; bulk
/// callers (class rendering) should use [`decompile_function_with`] with a
/// shared [`ImageCaches`].
pub fn decompile_function_text(code: &Bytecode, func: &Function) -> String {
    let caches = ImageCaches::build(code);
    decompile_function_with(code, func, &caches)
}

/// Per-image caches shared across many function decompiles.
pub struct ImageCaches {
    pub image: ImageIndex,
    pub tt: TypeTable,
}

impl ImageCaches {
    pub fn build(code: &Bytecode) -> Self {
        ImageCaches {
            image: ImageIndex::build(code),
            tt: TypeTable::new(code),
        }
    }
}

/// Lift + optimize + render with shared caches.
pub fn decompile_function_with(code: &Bytecode, func: &Function, caches: &ImageCaches) -> String {
    let mut ir = lift_with(code, func, &caches.image);
    crate::opt::optimize_with(code, func, &mut ir, caches.tt);
    render_function(&Ctx::new(code, func, &ir, caches.tt), &ir)
}

/// Decompile a whole class: fields, static fields, and every method.
/// Implemented in [`class`]; re-exported here for `lib.rs`.
pub fn decompile_class_text(code: &Bytecode, obj: &TypeObj) -> String {
    class::decompile_class_text(code, obj)
}

/// Render a block's statements into `out` (used by stmt:: for nesting).
pub(crate) fn render_block(ctx: &Ctx, block: StmtId, out: &mut Out) {
    stmt::render_block(ctx, block, out);
}
