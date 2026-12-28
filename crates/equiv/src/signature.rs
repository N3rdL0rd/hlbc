//! Behavioural signatures of HashLink functions.
//!
//! Port of `crashlink.equivalence.__init__`. `signature(code, func)` summarises
//! what a function does as a canonical digest; `equivalent` proves two
//! functions behave the same when their digests match.
//!
//! # Integration contract (INTEGRATE)
//!
//! The pipeline is `crate::lift::lift` (landed) → `crate::build::build` →
//! `crate::digest::digest`, driven by `crate::names::Namer` (landed).
//! `build` is still being written; [`imp`] holds a stand-in that always
//! reports `Unsupported`, so `signature()` returns
//! `Signature { digest: None, reason }` until it lands. To integrate, replace
//! the `imp::build` call in [`Inner::compute`] with the real
//! `crate::build::build` and make its `Built` implement
//! [`crate::digest::BuiltView`] (or return a type that does).

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, RwLock};

use hlbc::types::Function;
use hlbc::Bytecode;

use crate::digest;
use crate::lift::{self, Lifted};
use crate::names::{NameIndex, Namer};

/// The behavioural signature of one function.
#[derive(Clone, Debug)]
pub struct Signature {
    /// Hex digest, or `None` when the function could not be summarised.
    pub digest: Option<String>,
    /// Why there is no digest.
    pub reason: Option<String>,
}

impl Signature {
    /// True when the function could not be summarised (crashlink `__bool__`).
    pub fn is_none(&self) -> bool {
        self.digest.is_none()
    }

    /// True when both signatures exist and their digests match — proof the
    /// functions behave the same. False only means that is not shown.
    pub fn matches(&self, other: &Signature) -> bool {
        self.digest.is_some() && self.digest == other.digest
    }
}

impl std::fmt::Display for Signature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.digest {
            Some(d) => f.write_str(d),
            None => write!(f, "<none: {}>", self.reason.as_deref().unwrap_or("?")),
        }
    }
}

// ---------------------------------------------------------------------------
// Stand-ins for the parallel lift/build modules (INTEGRATE)
// ---------------------------------------------------------------------------

mod imp {
    use super::*;
    use crate::build;

    /// The real value-graph `Built` from `crate::build` (implements
    /// [`BuiltView`]).
    pub type Built = build::Built;

    /// The real builder: `crate::build::build`, with the error mapped to
    /// `String` for the signature pipeline.
    pub fn build(
        code: &Bytecode,
        func: &Function,
        lifted: Lifted,
        namer: &Namer,
        strict: bool,
        ignore_positions: bool,
    ) -> Result<Built, String> {
        build::build(code, func, lifted, namer, strict, ignore_positions)
            .map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Signer
// ---------------------------------------------------------------------------

thread_local! {
    /// Per-thread set of findexes currently being signed, keyed by `Inner`
    /// address. Recursion is synchronous, so a thread-local set gives the same
    /// cycle detection as crashlink's `_active` without locks or cross-thread
    /// interference (findexes collide across images, hence the per-signer key).
    static ACTIVE: std::cell::RefCell<HashMap<usize, HashSet<usize>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Shared per-image signing state. `code` is stored as `&'static` so the
/// `Namer`'s `'static` `function_digest` closure can call back into the
/// signer; every `Arc<Inner>` is either owned by a [`Signer`] (bounded by the
/// image borrow via `PhantomData`) or by a closure scoped to one `compute`
/// call, so the reference cannot outlive the `Bytecode`.
struct Inner {
    // SAFETY invariant: see struct doc. `code` must only be dereferenced while
    // an `Arc<Inner>` is alive, which is always within the image's lifetime.
    code: &'static Bytecode,
    strict: bool,
    ignore_positions: bool,
    names: Arc<NameIndex>,
    /// findex -> signature (memoised).
    done: RwLock<HashMap<usize, Signature>>,
}

impl Inner {
    fn self_key(&self) -> usize {
        self as *const Inner as usize
    }

    fn signature(&self, func: &Function) -> Signature {
        let key = func.findex.0;
        if let Some(sig) = self.done.read().unwrap().get(&key) {
            return sig.clone();
        }
        // Mark active for recursion detection on this thread.
        let self_key = self.self_key();
        ACTIVE.with(|a| {
            a.borrow_mut()
                .entry(self_key)
                .or_default()
                .insert(key);
        });
        let result = self.compute(func);
        ACTIVE.with(|a| {
            let mut m = a.borrow_mut();
            if let Some(s) = m.get_mut(&self_key) {
                s.remove(&key);
                if s.is_empty() {
                    m.remove(&self_key);
                }
            }
        });
        self.done.write().unwrap().insert(key, result.clone());
        result
    }

    fn is_active(&self, findex: usize) -> bool {
        let self_key = self.self_key();
        ACTIVE.with(|a| {
            a.borrow()
                .get(&self_key)
                .map(|s| s.contains(&findex))
                .unwrap_or(false)
        })
    }

    /// Digest for a lifted closure referenced by `func`. Reject recursive
    /// closure graphs: a single marker would conflate different back edges.
    fn anon_digest(&self, func: &Function) -> Result<String, String> {
        let key = func.findex.0;
        if self.is_active(key) {
            return Err("recursive lifted closure".to_string());
        }
        let sig = self.signature(func);
        match sig.digest {
            Some(d) => Ok(d),
            None => Err(format!(
                "a lifted closure has no signature ({})",
                sig.reason.as_deref().unwrap_or("?")
            )),
        }
    }

    /// The `Namer` digest callback: `Ok` digest, or record the failure in
    /// `err_slot` and return a placeholder (reported after `build`).
    fn namer_digest<'b>(
        inner: &'b Inner,
        err_slot: &Arc<Mutex<Option<String>>>,
    ) -> impl Fn(&Function) -> String + Send + Sync + 'static {
        // `inner` is `&'static` in practice (see `Inner::code` invariant): the
        // only `Arc<Inner>` alive during `compute` is the one `Signer` holds,
        // and `compute` cannot outlive it. We capture a raw pointer to avoid
        // needing an `Arc<Inner>` clone here (we only have `&Inner`).
        let ptr = inner as *const Inner as usize;
        let err = err_slot.clone();
        move |f: &Function| -> String {
            // SAFETY: `ptr` addresses the `Inner` owned by the `Arc` held by
            // the `Signer` running this `compute`; that `Arc` outlives the
            // `Namer` (and hence this closure), which is dropped before
            // `compute` returns.
            let inner = unsafe { &*(ptr as *const Inner) };
            match inner.anon_digest(f) {
                Ok(d) => d,
                Err(e) => {
                    *err.lock().unwrap() = Some(e);
                    String::new()
                }
            }
        }
    }

    fn compute(&self, func: &Function) -> Signature {
        let fail = |reason: String| Signature {
            digest: None,
            reason: Some(reason),
        };

        // An anon closure that fails to sign surfaces through `err_slot`
        // (crashlink raises `Unsupported` inside `build`; we defer it because
        // `Namer`'s digest callback returns `String`, not `Result`).
        let err_slot = Arc::new(Mutex::new(None::<String>));
        let namer = Namer::with_index(self.names.clone(), Self::namer_digest(self, &err_slot));

        // INTEGRATE: lift signature is `lift(code, ops, regs: &[RefType],
        // namer)`; regs are the function's register RefTypes directly.
        let lifted = match lift::lift(self.code, &func.ops, &func.regs, &namer) {
            Ok(l) => l,
            Err(e) => return fail(e.to_string()),
        };
        let built = match imp::build(self.code, func, lifted, &namer, self.strict, self.ignore_positions) {
            Ok(b) => b,
            Err(e) => return fail(e),
        };
        if let Some(e) = err_slot.lock().unwrap().take() {
            return fail(e);
        }
        let type_index = namer.type_index(self.code, func.t.0);
        if namer.unstable.load(std::sync::atomic::Ordering::Relaxed) {
            return fail("a reference with no stable name".to_string());
        }
        let header = format!(
            "v{}|strict={}|ip={}|type={}",
            3,
            self.strict as u8,
            self.ignore_positions as u8,
            type_index
        );
        match digest::digest(&built, &header) {
            Ok(d) => Signature {
                digest: Some(d),
                reason: None,
            },
            Err(e) => fail(e.to_string()),
        }
    }
}

/// Signatures for the functions of one bytecode image.
///
/// `Clone` shares the memoisation cache (cheap per-image handle). `&self`
/// methods are thread-safe: the done-cache is a `RwLock` and the recursion
/// set is thread-local.
pub struct Signer<'a> {
    inner: Arc<Inner>,
    _p: PhantomData<&'a Bytecode>,
}

impl<'a> Clone for Signer<'a> {
    fn clone(&self) -> Self {
        Signer {
            inner: self.inner.clone(),
            _p: PhantomData,
        }
    }
}

impl<'a> Signer<'a> {
    /// Like [`Signer::new`] but returns a `Signer<'static>` whose lifetime is
    /// unbounded. Sound only when the `Bytecode` is kept alive at least as
    /// long as every clone of the returned signer — e.g. when the signer is
    /// stored in the same `Arc` as the image it signs. Used by the score
    /// server's image cache so per-request signers can be memoised across
    /// requests.
    ///
    /// # Safety
    ///
    /// The caller must guarantee `code` outlives every use of the returned
    /// signer. Storing both in one `Arc` and never detaching the signer from
    /// that `Arc` satisfies this.
    pub unsafe fn new_static(code: &Bytecode, strict: bool, ignore_positions: bool) -> Signer<'static> {
        let code: &'static Bytecode = unsafe { &*(code as *const Bytecode) };
        Signer {
            inner: Arc::new(Inner {
                code,
                strict,
                ignore_positions,
                names: Arc::new(NameIndex::new(code)),
                done: RwLock::new(HashMap::new()),
            }),
            _p: PhantomData,
        }
    }

    pub fn new(code: &'a Bytecode, strict: bool, ignore_positions: bool) -> Self {
        // SAFETY: `Inner.code` is only dereferenced while an `Arc<Inner>` is
        // alive; every such Arc is owned by a `Signer<'a>` (bounded by the
        // image borrow via `PhantomData`) or reaches `compute` only through a
        // `Namer` closure dropped before `compute` returns — all within `'a`.
        let code: &'static Bytecode = unsafe { &*(code as *const Bytecode) };
        Signer {
            inner: Arc::new(Inner {
                code,
                strict,
                ignore_positions,
                names: Arc::new(NameIndex::new(code)),
                done: RwLock::new(HashMap::new()),
            }),
            _p: PhantomData,
        }
    }

    /// The signature of `func`, memoised per findex.
    pub fn signature(&self, func: &Function) -> Signature {
        self.inner.signature(func)
    }
}

/// The behavioural signature of `func` in `code`.
///
/// `ignore_positions` makes the source file and line a `haxe.PosInfos` was
/// built with irrelevant: they record where code sat in the source, which
/// recompiling decompiled output always changes.
///
/// INTEGRATE: crashlink caches one `Signer` per (image, strict,
/// ignore_positions) on the image. Here a fresh `Signer` is built per call —
/// correct but recomputes shared callees across calls. Callers scoring many
/// functions of one image should hold a [`Signer`] and reuse it.
pub fn signature(
    code: &Bytecode,
    func: &Function,
    strict: bool,
    ignore_positions: bool,
) -> Signature {
    Signer::new(code, strict, ignore_positions).signature(func)
}

/// True when the signatures match, proving the functions behave the same.
/// False only means that is not shown.
pub fn equivalent(
    code_a: &Bytecode,
    func_a: &Function,
    code_b: &Bytecode,
    func_b: &Function,
    strict: bool,
    ignore_positions: bool,
) -> bool {
    let a = signature(code_a, func_a, strict, ignore_positions);
    a.matches(&signature(code_b, func_b, strict, ignore_positions))
}
