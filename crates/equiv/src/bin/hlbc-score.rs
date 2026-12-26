//! `hlbc-score`: drop-in Rust replacement for Dead Cells Decomp's
//! `tools/score_server.py` scoring server.
//!
//! Speaks the same newline-delimited JSON protocol over stdin/stdout
//! (`--stdio`) or a Unix domain socket (`--socket PATH`, default
//! `/tmp/deadcells-score.sock`), plus one-shot batch modes.
//!
//! Request/response shapes match `score_server.py` exactly:
//!   {"hl": "<path>", "names": [...], "variants"?: bool,
//!    "pairs"?: [[orig, recomp], ...], "diff"?: bool,
//!    "strict"?: bool, "relaxed"?: bool, "use_equivalence"?: bool}
//!   -> {"results": [{name, score, verdict, orig_ops, recomp_ops,
//!                    recomp_name?, diff?, missing_in?, error?}, ...]}
//!
//! Verdicts: EQUIVALENT when behavioural signatures match, EXACT when the
//! opcode score is 1.0, DIFFERENT otherwise, MISSING when a side lacks the
//! function.
//!
//! Extra ops (not in the Python server, additive only):
//!   {"op":"compare"|"score-all", "hl": path, ...} -> compare_project report
//!   {"op":"info", "hl"?: path}                     -> image stats
//!   {"op":"funcs", "hl"?: path, "query": substr}   -> matching names
//!   {"op":"lookup", "name": "...", "hl"?: path}    -> name resolution
//!
//! All scoring lives in `hlbc_equiv::score` (port of diff_opcodes.py);
//! this binary is transport + image cache + JSON shaping only.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use hlbc::index::{full_func_name, SearchIndex};
use hlbc::{Bytecode, FunPtr};
use hlbc_equiv::score::{self, CompareOptions, ProjectReport, ScoreOneResult};
use hlbc_equiv::Signer;
use rayon::prelude::*;
use serde_json::{json, Map, Value};

const DEFAULT_SOCKET: &str = "/tmp/deadcells-score.sock";
/// Default cap on cached recompiled images (tunable via `--max-cache`).
/// Each entry holds a full `Bytecode` (~hundreds of MB for hlboot.dat), so
/// the cap bounds resident memory; 16 is ~a few GB worst case.
const DEFAULT_MAX_CACHE: usize = 16;

type CacheKey = (String, i64, u64);

/// Tiny LRU over a `HashMap` + recency `VecDeque`. Capacity is small (the
/// whole point is bounding memory), so O(n) order maintenance is fine.
struct LruCache {
    map: HashMap<CacheKey, Arc<ImageEntry>>,
    /// Most-recently-used at the back.
    order: std::collections::VecDeque<CacheKey>,
    cap: usize,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: std::collections::VecDeque::new(),
            cap: cap.max(1),
        }
    }
    fn get(&mut self, key: &CacheKey) -> Option<Arc<ImageEntry>> {
        let hit = self.map.get(key).cloned();
        if hit.is_some() {
            // Move to back (most-recently-used).
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                let k = self.order.remove(pos).unwrap();
                self.order.push_back(k);
            }
        }
        hit
    }
    fn insert(&mut self, key: CacheKey, entry: Arc<ImageEntry>) {
        if self.map.contains_key(&key) {
            // Refresh recency without duplicating.
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key.clone());
            self.map.insert(key, entry);
            return;
        }
        while self.map.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, entry);
    }
}

// ---------------------------------------------------------------------------
// Scorer — port of score_server.Scorer (image cache + handle dispatch)
// ---------------------------------------------------------------------------

/// A cached recompiled image. Signers are built lazily on first use and kept
/// here so signature memoisation (`done` map) persists across requests instead
/// of being rebuilt per call — the `&'static` inside each signer points into
/// `code`, which lives exactly as long as this entry (same `Arc`), satisfying
/// `Signer::new_static`'s contract.
struct ImageEntry {
    code: Bytecode,
    index: SearchIndex,
    /// (strict, relaxed) signers, ignore_positions=true, built on first use.
    signers: OnceLock<(Signer<'static>, Signer<'static>)>,
}

impl ImageEntry {
    /// The (strict, relaxed) signer pair, building them on first call.
    fn signers(&self) -> &(Signer<'static>, Signer<'static>) {
        self.signers.get_or_init(|| {
            // SAFETY: `self.code` lives inside this `ImageEntry`, which is
            // kept alive by the same `Arc` as the signers stored here; the
            // signers can never be used after `self` is dropped.
            unsafe {
                (
                    Signer::new_static(&self.code, true, true),
                    Signer::new_static(&self.code, false, true),
                )
            }
        })
    }
}

struct Scorer {
    original: Bytecode,
    orig_index: SearchIndex,
    /// Cached (strict, relaxed) signers for the original image, built lazily.
    /// Same co-lifetime argument as `ImageEntry::signers`.
    orig_signers: OnceLock<(Signer<'static>, Signer<'static>)>,
    /// (path, mtime_ns, size) -> ImageEntry, LRU-bounded.
    cache: Mutex<LruCache>,
    /// Serialises recomp loads (Python `_load_lock`).
    loading: Mutex<()>,
}

impl Scorer {
    fn new(original_path: &str) -> Result<Self, String> {
        Self::with_cache_cap(original_path, DEFAULT_MAX_CACHE)
    }

    fn with_cache_cap(original_path: &str, max_cache: usize) -> Result<Self, String> {
        eprintln!("loading original {} ...", original_path);
        let original = Bytecode::from_file(original_path)
            .map_err(|e| format!("cannot load original {:?}: {}", original_path, e))?;
        let orig_index = SearchIndex::build(&original);
        eprintln!(
            "original ready ({} functions)",
            original.functions().count()
        );
        Ok(Self {
            original,
            orig_index,
            orig_signers: OnceLock::new(),
            cache: Mutex::new(LruCache::new(max_cache)),
            loading: Mutex::new(()),
        })
    }

    /// The original image's (strict, relaxed) signers, memoised across
    /// requests. `&self.original` is stable for the Scorer's lifetime.
    fn orig_signers(&self) -> &(Signer<'static>, Signer<'static>) {
        self.orig_signers.get_or_init(|| {
            // SAFETY: `self.original` is owned by `self` for the Scorer's
            // whole lifetime; signers stored in `self` never outlive it.
            unsafe {
                (
                    Signer::new_static(&self.original, true, true),
                    Signer::new_static(&self.original, false, true),
                )
            }
        })
    }

    fn recompiled(&self, hl_path: &str) -> Result<Arc<ImageEntry>, String> {
        let p = PathBuf::from(hl_path);
        let p = if p.is_absolute() {
            p
        } else {
            std::env::current_dir().map_err(|e| e.to_string())?.join(p)
        };
        let md =
            std::fs::metadata(&p).map_err(|e| format!("cannot load hl {:?}: {}", hl_path, e))?;
        let mtime_ns = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);
        let key: CacheKey = (p.to_string_lossy().to_string(), mtime_ns, md.len());
        {
            let mut cache = self.cache.lock().unwrap();
            if let Some(hit) = cache.get(&key) {
                return Ok(hit.clone());
            }
        }
        // One load at a time so concurrent requests for the same image share
        // a single load (Python uses _load_lock + re-check).
        let loading = self.loading.lock().unwrap();
        {
            let mut cache = self.cache.lock().unwrap();
            if let Some(hit) = cache.get(&key) {
                return Ok(hit.clone());
            }
        }
        eprintln!("loading recompiled {} ...", p.display());
        let code =
            Bytecode::from_file(&p).map_err(|e| format!("cannot load hl {:?}: {}", hl_path, e))?;
        let index = SearchIndex::build(&code);
        let entry = Arc::new(ImageEntry {
            code,
            index,
            signers: OnceLock::new(),
        });
        {
            let mut cache = self.cache.lock().unwrap();
            cache.insert(key, entry.clone());
        }
        drop(loading);
        Ok(entry)
    }

    /// score_server.handle — request dispatch. `op` selects the mode;
    /// absent/"score" is the Python protocol verbatim.
    fn handle(&self, req: &Value) -> Value {
        let Some(obj) = req.as_object() else {
            return json!({"error": "request must be a JSON object"});
        };
        let op = obj.get("op").and_then(Value::as_str).unwrap_or("score");
        match op {
            "compare" | "score-all" | "compare_project" => self.handle_compare(obj),
            "info" => self.handle_info(obj),
            "funcs" => self.handle_funcs(obj),
            "lookup" => self.handle_lookup(obj),
            _ => self.handle_score(obj),
        }
    }

    /// The Python score_server request handler, field-for-field.
    fn handle_score(&self, obj: &Map<String, Value>) -> Value {
        let hl = obj.get("hl").or_else(|| obj.get("recompiled"));
        let variants = obj
            .get("variants")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let names = obj.get("names");
        let pairs = obj.get("pairs");
        let want_diff = obj.get("diff").and_then(Value::as_bool).unwrap_or(false);
        // diff_opcodes flags (not in score_server.py, accepted for parity).
        let strict = obj.get("strict").and_then(Value::as_bool).unwrap_or(true);
        let relaxed = obj.get("relaxed").and_then(Value::as_bool).unwrap_or(false);
        let strict = if relaxed { false } else { strict };
        let use_equivalence = obj
            .get("use_equivalence")
            .or_else(|| obj.get("equivalence"))
            .and_then(Value::as_bool)
            .unwrap_or(true)
            && !obj
                .get("no_equivalence")
                .and_then(Value::as_bool)
                .unwrap_or(false);

        let hl_ok = hl
            .and_then(Value::as_str)
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        if !hl_ok {
            return json!({"error": "request requires 'hl' (path to recompiled hl)"});
        }
        let hl = hl.unwrap().as_str().unwrap();

        if obj.contains_key("pairs") {
            if obj.contains_key("names") || variants {
                return json!({"error": "'pairs' cannot be combined with 'names' or 'variants'"});
            }
            let ok = pairs
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter().all(|p| {
                        p.as_array()
                            .map(|q| q.len() == 2 && q.iter().all(|x| x.is_string()))
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            if !ok {
                return json!({
                    "error": "'pairs' must be a list of [original name, recompiled name]"
                });
            }
        } else {
            let ok = names
                .and_then(Value::as_array)
                .map(|a| a.iter().all(|x| x.is_string()))
                .unwrap_or(false);
            if !ok {
                return json!({"error": "request requires 'names' (list of strings)"});
            }
        }

        let recomp = match self.recompiled(hl) {
            Ok(r) => r,
            Err(e) => return json!({"error": e}),
        };
        let (code, idx) = (&recomp.code, &recomp.index);
        // Reuse the per-image signers so signature memoisation persists
        // across requests (strict flag selects the variant).
        let (orig_strict, orig_relaxed) = self.orig_signers();
        let orig_signer = if strict { orig_strict } else { orig_relaxed };
        let (recomp_strict, recomp_relaxed) = recomp.signers();
        let recomp_signer = if strict { recomp_strict } else { recomp_relaxed };

        // Build the (orig_name, recomp_name) pair list exactly like Python.
        let pair_list: Vec<(String, Option<String>)> = if let Some(pairs) = pairs {
            pairs
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    let a = p.as_array().unwrap();
                    (
                        a[0].as_str().unwrap().to_string(),
                        Some(a[1].as_str().unwrap().to_string()),
                    )
                })
                .collect()
        } else {
            let names: Vec<String> = names
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap().to_string())
                .collect();
            if variants {
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                score::variant_pairs(&refs, idx, code)
                    .into_iter()
                    .map(|(n, r)| (n.to_string(), r))
                    .collect()
            } else {
                names.into_iter().map(|n| (n, None)).collect()
            }
        };

        let mut results = Vec::new();
        for (name, recomp_name) in pair_list {
            if recomp_name.is_none() && variants {
                // Never score the unmodified method when its siblings were not
                // emitted (score_server.py variant_pairs None branch).
                results.push(json!({
                    "name": name, "score": 0.0, "verdict": "MISSING",
                    "orig_ops": 0, "recomp_ops": 0, "missing_in": "variants",
                }));
                continue;
            }
            // score.rs's score_one uses Signer for both signatures; use_equivalence
            // isn't a parameter there (it always tries signatures, matching
            // score_server.py which has no such flag). For parity with
            // diff_opcodes --no-equivalence we short-circuit below.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                score_one_result(
                    &self.original,
                    &self.orig_index,
                    code,
                    idx,
                    &name,
                    recomp_name.as_deref(),
                    want_diff,
                    use_equivalence,
                    orig_signer,
                    recomp_signer,
                )
            }));
            let mut result = match result {
                Ok(v) => v,
                Err(_) => ScoreOneResult {
                    name: name.clone(),
                    score: 0.0,
                    verdict: score::verdict::ERROR.into(),
                    orig_ops: 0,
                    recomp_ops: 0,
                    missing_in: None,
                    diff: None,
                    recomp_name: None,
                    error: Some("panic".into()),
                },
            };
            // Python adds recomp_name only when it differs from name.
            if let Some(rn) = recomp_name {
                if rn != name {
                    result.recomp_name = Some(rn);
                }
            }
            results.push(serde_json::to_value(&result).unwrap());
        }
        json!({"results": results})
    }

    /// {"op":"compare", "hl": path, "strict"?, "relaxed"?,
    ///  "use_equivalence"?, "game_only"?, "game_names"?, "src_dirs"?}
    /// -> {"results": {name: FunctionResult}, "summary": {...}}
    fn handle_compare(&self, obj: &Map<String, Value>) -> Value {
        let hl = obj.get("hl").or_else(|| obj.get("recompiled"));
        let Some(hl) = hl.and_then(Value::as_str) else {
            return json!({"error": "request requires 'hl' (path to recompiled hl)"});
        };
        let recomp = match self.recompiled(hl) {
            Ok(r) => r,
            Err(e) => return json!({"error": e}),
        };
        let code = &recomp.code;
        let relaxed = obj.get("relaxed").and_then(Value::as_bool).unwrap_or(false);
        let strict = obj.get("strict").and_then(Value::as_bool).unwrap_or(true) && !relaxed;
        let use_equivalence = obj
            .get("use_equivalence")
            .or_else(|| obj.get("equivalence"))
            .and_then(Value::as_bool)
            .unwrap_or(true)
            && !obj
                .get("no_equivalence")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        // game_only: derive top-level names from src dirs (deadcells/src/game
        // [+ windows]) like diff_opcodes.game_top_level_names, or accept an
        // explicit "game_names" array.
        let game_names: Option<std::collections::HashSet<String>> = if obj
            .get("game_only")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            if let Some(arr) = obj.get("game_names").and_then(Value::as_array) {
                Some(
                    arr.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect(),
                )
            } else {
                let mut dirs: Vec<String> = obj
                    .get("src_dirs")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                if dirs.is_empty() {
                    // Conventional default relative to cwd.
                    dirs.push("deadcells/src/game".to_string());
                    if obj
                        .get("include_windows")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        dirs.push("deadcells/src/windows".to_string());
                    }
                }
                let dir_refs: Vec<&std::path::Path> =
                    dirs.iter().map(std::path::Path::new).collect();
                Some(score::game_top_level_names(&dir_refs, false))
            }
        } else {
            None
        };
        let name_filter: Option<Box<dyn Fn(&str) -> bool>> = game_names.map(|names| {
            Box::new(move |n: &str| score::is_game_function(n, &names)) as Box<dyn Fn(&str) -> bool>
        });
        let opts = CompareOptions {
            strict,
            use_equivalence,
            name_filter: name_filter.as_deref(),
        };
        let report: ProjectReport = score::compare_projects(&self.original, code, opts);
        json!({"results": report.results, "summary": report.summary})
    }

    fn handle_info(&self, obj: &Map<String, Value>) -> Value {
        let mut out = Map::new();
        out.insert("original".into(), image_info(&self.original));
        if let Some(hl) = obj
            .get("hl")
            .or_else(|| obj.get("recompiled"))
            .and_then(Value::as_str)
        {
            match self.recompiled(hl) {
                Ok(r) => {
                    out.insert("recompiled".into(), image_info(&r.code));
                }
                Err(e) => {
                    out.insert("recompiled_error".into(), json!(e));
                }
            }
        }
        Value::Object(out)
    }

    /// {"op":"funcs", "hl"?: path, "query": substring} -> {"results": [names]}
    fn handle_funcs(&self, obj: &Map<String, Value>) -> Value {
        let query = obj.get("query").and_then(Value::as_str).unwrap_or("");
        if let Some(hl) = obj
            .get("hl")
            .or_else(|| obj.get("recompiled"))
            .and_then(Value::as_str)
        {
            match self.recompiled(hl) {
                Ok(r) => {
                    let names: Vec<String> = r
                        .index
                        .search(&r.code, query)
                        .iter()
                        .map(|f| full_func_name(&r.code, *f))
                        .collect();
                    json!({"results": names})
                }
                Err(e) => json!({"error": e}),
            }
        } else {
            let names: Vec<String> = self
                .orig_index
                .search(&self.original, query)
                .iter()
                .map(|f| full_func_name(&self.original, *f))
                .collect();
            json!({"results": names})
        }
    }

    /// {"op":"lookup", "name": "...", "hl"?: path} -> {"matches": [...]}
    fn handle_lookup(&self, obj: &Map<String, Value>) -> Value {
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return json!({"error": "lookup requires 'name'"});
        };
        if let Some(hl) = obj
            .get("hl")
            .or_else(|| obj.get("recompiled"))
            .and_then(Value::as_str)
        {
            match self.recompiled(hl) {
                Ok(r) => {
                    lookup_response(&r.code, &r.index, name)
                }
                Err(e) => json!({"error": e}),
            }
        } else {
            lookup_response(&self.original, &self.orig_index, name)
        }
    }
}

/// score_one honoring use_equivalence (score.rs's version always signs;
/// score_server.py has no such flag, so this only matters for the extra ops).
fn score_one_result(
    original: &Bytecode,
    orig_idx: &SearchIndex,
    code: &Bytecode,
    idx: &SearchIndex,
    name: &str,
    recomp_name: Option<&str>,
    want_diff: bool,
    use_equivalence: bool,
    orig_signer: &Signer<'_>,
    recomp_signer: &Signer<'_>,
) -> ScoreOneResult {
    if use_equivalence {
        return score::score_one(
            original,
            orig_idx,
            code,
            idx,
            name,
            recomp_name,
            want_diff,
            orig_signer,
            recomp_signer,
        );
    }
    // --no-equivalence: opcode score only; EXACT iff 1.0 else DIFFERENT.
    let of = orig_idx.find(original, name);
    let Some(orig_fun) = of.iter().find_map(|f| f.as_fn()) else {
        return ScoreOneResult {
            name: name.to_string(),
            score: 0.0,
            verdict: score::verdict::MISSING.into(),
            orig_ops: 0,
            recomp_ops: 0,
            missing_in: Some("original".into()),
            diff: None,
            recomp_name: None,
            error: None,
        };
    };
    let rf = idx.find(code, recomp_name.unwrap_or(name));
    let Some(recomp_fun) = rf.iter().find_map(|f| f.as_fn()) else {
        return ScoreOneResult {
            name: name.to_string(),
            score: 0.0,
            verdict: score::verdict::MISSING.into(),
            orig_ops: score::func_asm_lines(original, orig_fun).len(),
            recomp_ops: 0,
            missing_in: Some("recompiled".into()),
            diff: None,
            recomp_name: None,
            error: None,
        };
    };
    let oa = score::func_asm_lines(original, orig_fun);
    let rb = score::func_asm_lines(code, recomp_fun);
    let s = score::score(&oa, &rb);
    ScoreOneResult {
        name: name.to_string(),
        score: s,
        verdict: if s == 1.0 {
            score::verdict::EXACT
        } else {
            score::verdict::DIFFERENT
        }
        .into(),
        orig_ops: oa.len(),
        recomp_ops: rb.len(),
        missing_in: None,
        diff: if want_diff {
            Some(score::unified_diff(&oa, &rb, "orig", "rec", 2))
        } else {
            None
        },
        recomp_name: recomp_name.map(String::from),
        error: None,
    }
}

fn lookup_response(code: &Bytecode, idx: &SearchIndex, name: &str) -> Value {
    let found = idx.find(code, name);
    let funcs: Vec<Value> = found
        .iter()
        .map(|f| {
            json!({
                "findex": f.findex().0,
                "name": full_func_name(code, *f),
                "kind": if f.is_fun() { "function" } else { "native" },
            })
        })
        .collect();
    json!({"name": name, "matches": funcs})
}

fn image_info(code: &Bytecode) -> Value {
    // `functions()` iterates every findex slot — HL functions AND native
    // stubs interleaved — so the raw count exceeds the number of decompilable
    // Haxe functions (which is what the Python server's SearchIndex counted).
    // Report both so callers aren't confused by the larger number.
    let mut hl_functions = 0usize;
    let mut native_funs = 0usize;
    for f in code.functions() {
        match f {
            FunPtr::Fun(_) => hl_functions += 1,
            FunPtr::Native(_) => native_funs += 1,
        }
    }
    json!({
        // Total findex-resolvable entries (functions + natives), matching
        // `code.functions().count()`.
        "functions": hl_functions + native_funs,
        // Haxe functions only (decompilable), analogous to Python's count.
        "hl_functions": hl_functions,
        // Native stubs reachable through the findex space.
        "native_entries": native_funs,
        "natives": code.natives.len(),
        "types": code.types.len(),
        "strings": code.strings.len(),
        "version": code.version,
    })
}

// ---------------------------------------------------------------------------
// Transports
// ---------------------------------------------------------------------------

fn respond(line: &str, scorer: &Scorer) -> String {
    if line.trim().is_empty() {
        return String::new();
    }
    let resp = match serde_json::from_str::<Value>(line) {
        Ok(req) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scorer.handle(&req)))
            .unwrap_or_else(|_| json!({"error": "internal error"})),
        Err(e) => json!({"error": format!("invalid JSON: {}", e)}),
    };
    let mut s = serde_json::to_string(&resp).unwrap_or_else(|_| "{\"error\":\"serialize\"}".into());
    s.push('\n');
    s
}

/// Resolved opcode lines of `name`, empty when the image has no such function.
fn asm_of(code: &Bytecode, index: &SearchIndex, name: &str) -> Vec<String> {
    index
        .find(code, name)
        .iter()
        .find_map(|f| f.as_fn())
        .map(|f| score::func_asm_lines(code, f))
        .unwrap_or_default()
}

fn serve_stdio(scorer: &Scorer) {
    eprintln!("serving on stdin/stdout");
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let resp = respond(&line, scorer);
        if resp.is_empty() {
            continue;
        }
        if out.write_all(resp.as_bytes()).is_err() {
            break;
        }
        let _ = out.flush();
    }
}

fn serve_socket(scorer: &Scorer, sock_path: &str) -> i32 {
    use std::os::unix::net::{UnixListener, UnixStream};
    let path = PathBuf::from(sock_path);
    if path.exists() {
        // Probe like the Python server: a live listener means we refuse.
        if UnixStream::connect(&path).is_ok() {
            eprintln!(
                "error: a server is already listening on {}; stop it first",
                sock_path
            );
            return 2;
        }
        let _ = std::fs::remove_file(&path);
    }
    let listener = match UnixListener::bind(&path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {}: {}", sock_path, e);
            return 1;
        }
    };
    eprintln!("serving on {}", sock_path);
    // Scorer is Sync; threads borrow it for the process lifetime. Leak a
    // reference rather than wrap in Arc (server runs until killed).
    let scorer_ref: &'static Scorer = unsafe { &*(scorer as *const Scorer) };
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                std::thread::spawn(move || handle_conn(stream, scorer_ref));
            }
            Err(_) => break,
        }
    }
    let _ = std::fs::remove_file(&path);
    0
}

fn handle_conn(stream: std::os::unix::net::UnixStream, scorer: &Scorer) {
    let reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut writer = match stream.try_clone() {
        Ok(s) => BufWriter::new(s),
        Err(_) => return,
    };
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let resp = respond(&line, scorer);
        if resp.is_empty() {
            continue;
        }
        if writer.write_all(resp.as_bytes()).is_err() || writer.flush().is_err() {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut original: Option<String> = None;
    let mut recomp: Option<String> = None;
    let mut socket: Option<String> = None;
    let mut stdio = false;
    let mut max_cache: usize = DEFAULT_MAX_CACHE;
    let mut names: Vec<String> = Vec::new();
    let mut compare_all = false;
    let mut diff = false;
    let mut variants = false;
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut game_src: Vec<PathBuf> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--original" | "--orig" | "-o" => {
                i += 1;
                original = args.get(i).cloned();
            }
            "--recompiled" | "--recomp" | "--hl" => {
                i += 1;
                recomp = args.get(i).cloned();
            }
            "--socket" => {
                i += 1;
                socket = args.get(i).cloned();
            }
            "--stdio" => stdio = true,
            "--max-cache" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    max_cache = v.max(1);
                }
            }
            "--compare" | "--score-all" | "--compare-all" => compare_all = true,
            "--diff" => diff = true,
            "--game-src" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    game_src.push(PathBuf::from(p));
                }
            }
            "--variants" => variants = true,
            "--name" | "-n" => {
                i += 1;
                if let Some(n) = args.get(i) {
                    names.push(n.clone());
                }
            }
            "--pair" => {
                // --pair ORIG RECOMP (repeatable)
                if i + 2 < args.len() {
                    pairs.push((args[i + 1].clone(), args[i + 2].clone()));
                    i += 2;
                }
            }
            "--help" | "-h" => {
                println!(
                    "hlbc-score — HashLink bytecode scoring server\n\
                     \n\
                     Server mode (default when no --recomp):\n\
                     \x20 --original PATH   original hlboot.dat (default: hlboot.dat)\n\
                     \x20 --socket PATH     Unix socket path (default: {})\n\
                     \x20 --stdio           read newline-delimited JSON on stdin\n\
                     \x20 --max-cache N     cached recompiled images (default: {})\n\
                     \n\
                     Request JSON (score_server.py protocol):\n\
                     \x20 {{\"hl\": \"<recomp .dat>\", \"names\": [...], \"variants\": bool,\n\
                     \x20   \"pairs\": [[orig, recomp], ...], \"diff\": bool}}\n\
                     \x20 -> {{\"results\": [{{name, score, verdict, orig_ops, recomp_ops, ...}}]}}\n\
                     Extra ops: \"compare\"/\"score-all\", \"info\", \"funcs\", \"lookup\".\n\
                     \n\
                     One-shot mode (--recomp PATH):\n\
                     \x20 --compare         compare_project over all original functions\n\
                     \x20 --name NAME       score functions (repeatable, or positional)\n\
                     \x20 --pair O R        score recomp name R against original O\n\
                     \x20 --variants        discover __vN siblings for names\n\
                     \x20 --diff            include unified diffs (with --compare, also raw_score)\n\
                     \x20 --game-src DIR    with --compare, only classes and packages found in DIR (repeatable)\n",
                    DEFAULT_SOCKET, DEFAULT_MAX_CACHE
                );
                return;
            }
            other => {
                if !other.starts_with('-') {
                    names.push(other.to_string());
                }
            }
        }
        i += 1;
    }

    let original = original.unwrap_or_else(|| "hlboot.dat".to_string());
    let scorer = match Scorer::with_cache_cap(&original, max_cache) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };

    if let Some(recomp_path) = recomp {
        let recomp = match scorer.recompiled(&recomp_path) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", json!({"error": e}));
                std::process::exit(1);
            }
        };
        let code = &recomp.code;
        let idx = &recomp.index;
        let (orig_strict, _) = scorer.orig_signers();
        let (recomp_strict, _) = recomp.signers();
        let orig_signer = orig_strict;
        let recomp_signer = recomp_strict;
        if compare_all || (names.is_empty() && pairs.is_empty()) {
            let game = (!game_src.is_empty()).then(|| {
                let dirs: Vec<&Path> = game_src.iter().map(PathBuf::as_path).collect();
                score::game_top_level_names(&dirs, false)
            });
            if game.as_ref().is_some_and(|g| g.is_empty()) {
                eprintln!("error: --game-src holds no classes or packages");
                std::process::exit(1);
            }
            let filter = game
                .as_ref()
                .map(|g| move |name: &str| score::is_game_function(name, g));
            let report: ProjectReport = score::compare_projects(
                &scorer.original,
                code,
                CompareOptions {
                    strict: true,
                    use_equivalence: true,
                    name_filter: filter.as_ref().map(|f| f as &dyn Fn(&str) -> bool),
                },
            );
            let mut results = serde_json::to_value(&report.results).unwrap();
            if diff {
                let differing: Vec<(&String, f64, String)> = report
                    .results
                    .par_iter()
                    .filter(|(_, r)| r.status != "matched")
                    .map(|(name, _)| {
                        let a = asm_of(&scorer.original, &scorer.orig_index, name);
                        let b = asm_of(code, idx, name);
                        let raw = if b.is_empty() { 0.0 } else { score::score(&a, &b) };
                        let text = score::unified_diff(&a, &b, "original", "recompiled", 3);
                        (name, raw, text)
                    })
                    .collect();
                for (name, raw, text) in differing {
                    results[name]["raw_score"] = raw.into();
                    results[name]["diff"] = text.into();
                }
            }
            println!("{}", json!({"results": results, "summary": report.summary}));
            return;
        }
        let pair_list: Vec<(String, Option<String>)> = if !pairs.is_empty() {
            pairs.into_iter().map(|(o, r)| (o, Some(r))).collect()
        } else if variants {
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            score::variant_pairs(&refs, idx, code)
                .into_iter()
                .map(|(n, r)| (n.to_string(), r))
                .collect()
        } else {
            names.into_iter().map(|n| (n, None)).collect()
        };
        let mut results = Vec::new();
        for (name, recomp_name) in pair_list {
            if recomp_name.is_none() && variants {
                results.push(json!({
                    "name": name, "score": 0.0, "verdict": "MISSING",
                    "orig_ops": 0, "recomp_ops": 0, "missing_in": "variants",
                }));
                continue;
            }
            let mut r = score::score_one(
                &scorer.original,
                &scorer.orig_index,
                code,
                idx,
                &name,
                recomp_name.as_deref(),
                diff,
                orig_signer,
                recomp_signer,
            );
            if let Some(rn) = &recomp_name {
                if *rn != name {
                    r.recomp_name = Some(rn.clone());
                }
            }
            results.push(serde_json::to_value(&r).unwrap());
        }
        println!("{}", json!({"results": results}));
        return;
    }

    if stdio {
        serve_stdio(&scorer);
        return;
    }
    let sock = socket.unwrap_or_else(|| DEFAULT_SOCKET.to_string());
    std::process::exit(serve_socket(&scorer, &sock));
}
