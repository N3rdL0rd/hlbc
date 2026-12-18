//! Class-level type recovery: abstracts (`abstracts.py`), interfaces and
//! `Type.initClass` registration (`typeinit.py`), interface-typed value
//! recovery (`interfaces.py`) and `@:` runtime metadata (`metadata.py`).
//!
//! Everything here is a pure function of the [`Bytecode`]: no IR is needed.
//! Per-image results are computed lazily and cached by the bytecode's address
//! (a `Bytecode` isn't `Hash`/`Eq`; crashlink used `id(code)` + weakref the
//! same way).
//!
//! Naming model (hlbc): a class has a static half (`$Name`, `Type::Obj`) and
//! a dynamic half (`Name`, `Type::Obj`); [`TypeObj::get_static_type`] links
//! the dynamic half back to its static half through the global slot. An
//! interface is a static half registered by `Type.initClass` whose instance
//! type is `Type::Virtual`. An abstract's members live on a `$Name_Impl_`
//! class. `Type::Struct` is accepted wherever a class `TypeObj` is expected.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use hlbc::opcodes::Opcode;
use hlbc::types::{FunPtr, Function, RefFun, RefString, RefType, Type, TypeObj};
use hlbc::{Bytecode, Resolve};

// ============================================================================
// Name helpers (crashlink `core.destaticify` / `is_static_name`)
// ============================================================================

/// `destaticify`: strip the static marker `$` from the last path segment and
/// the `_` module prefix from a bare first segment (`pkg._Mod.T` -> `pkg.Mod.T`).
fn destaticify(s: &str) -> String {
    let (path, class) = match s.rfind('.') {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => ("", s),
    };
    let class = class.strip_prefix('$').unwrap_or(class);
    let path = if path.starts_with('_') && !path.contains('.') {
        ""
    } else {
        path
    };
    if path.is_empty() {
        class.to_string()
    } else {
        format!("{path}.{class}")
    }
}

/// `is_static_name`: the last qualifier starts with `$`.
fn is_static_name(s: &str) -> bool {
    s.rsplit('.').next().is_some_and(|last| last.starts_with('$'))
}

fn name_of(code: &Bytecode, s: RefString) -> String {
    if s.0 == 0 {
        String::new()
    } else {
        code[s].to_string()
    }
}

/// crashlink's `partial_func_name`: bare member name, `"<none>"` when the
/// function isn't bound to a proto or field.
fn partial_name(code: &Bytecode, fun: RefFun) -> String {
    match code.get(fun) {
        FunPtr::Fun(f) => {
            let n = name_of(code, f.name);
            if n.is_empty() {
                "<none>".to_string()
            } else {
                n
            }
        }
        FunPtr::Native(n) => code[n.name].to_string(),
    }
}

/// crashlink's `full_func_name`: `Owner.name` (the `$` marker kept).
fn qualified_name(code: &Bytecode, fun: RefFun) -> String {
    match code.get(fun) {
        FunPtr::Fun(f) => {
            let name = partial_name(code, fun);
            match f.parent.and_then(|p| p.as_obj(code)) {
                Some(obj) => format!("{}.{}", name_of(code, obj.name), name),
                None => name,
            }
        }
        FunPtr::Native(n) => format!("{}.{}", code[n.lib], code[n.name]),
    }
}

fn fun_at(code: &Bytecode, findex: RefFun) -> Option<&Function> {
    code.get(findex).as_fn()
}

/// crashlink's `is_std`: natives count as std; a function is std when the
/// file of its first debug entry contains "std".
fn is_std_fun(code: &Bytecode, findex: RefFun) -> bool {
    match code.get(findex) {
        FunPtr::Native(_) => true,
        FunPtr::Fun(f) => {
            if let (Some(files), Some(di)) = (&code.debug_files, &f.debug_info) {
                if let Some(&(file, _)) = di.first() {
                    return files.get(file).is_some_and(|n| n.contains("std"));
                }
            }
            false
        }
    }
}

// ============================================================================
// Shared image tables
// ============================================================================

/// Maps a `TypeObj` (by address) to the index of the `code.types` slot holding
/// it. `hlbc` gives no back-pointer, and the same `TypeObj` can appear under
/// `Type::Obj` and `Type::Struct`, so we keep the first slot.
fn obj_index_map(code: &Bytecode) -> HashMap<usize, usize> {
    let mut map = HashMap::with_capacity(code.types.len());
    for (i, t) in code.types.iter().enumerate() {
        if let Some(o) = t.get_type_obj() {
            map.entry(o as *const TypeObj as usize).or_insert(i);
        }
    }
    map
}

fn ti_of(map: &HashMap<usize, usize>, obj: &TypeObj) -> Option<usize> {
    map.get(&(obj as *const TypeObj as usize)).copied()
}

/// The dynamic half's type index of a static-half `TypeObj` (`$Name` -> `Name`),
/// or of a dynamic half itself.
fn dynamic_ti(code: &Bytecode, ti: usize) -> Option<usize> {
    let (Type::Obj(o) | Type::Struct(o)) = &code.types[ti] else {
        return None;
    };
    let name = name_of(code, o.name);
    if !is_static_name(&name) {
        return Some(ti);
    }
    // Static half: find the dynamic `TypeObj` whose name drops the `$`.
    let stripped = name.replacen('$', "", 1);
    code.types.iter().position(|t| {
        t.get_type_obj()
            .is_some_and(|d| name_of(code, d.name) == stripped)
    })
}

/// The static half's type index of a dynamic-half `TypeObj`, or of a static
/// half itself.
fn static_ti(code: &Bytecode, ti: usize) -> Option<usize> {
    let (Type::Obj(o) | Type::Struct(o)) = &code.types[ti] else {
        return None;
    };
    let name = name_of(code, o.name);
    if is_static_name(&name) {
        return Some(ti);
    }
    // Dynamic half: `global` indexes the global slot holding the static type.
    if o.global.0 == 0 || o.global.0 > code.globals.len() {
        return None;
    }
    let gt = code.globals[o.global.0 - 1];
    matches!(code.types[gt.0], Type::Obj(_) | Type::Struct(_)).then_some(gt.0)
}

/// `obj` and its ancestors, root first (crashlink `_chain`).
fn chain<'a>(code: &'a Bytecode, obj: &'a TypeObj) -> Vec<&'a TypeObj> {
    let mut out: Vec<&'a TypeObj> = Vec::new();
    let mut cur = Some(obj);
    while let Some(o) = cur {
        if out.iter().any(|seen| std::ptr::eq(*seen, o)) {
            break;
        }
        out.push(o);
        cur = o
            .super_
            .filter(|s| s.0 != 0)
            .and_then(|s| code.types[s.0].get_type_obj());
    }
    out.reverse();
    out
}

// ============================================================================
// abstracts.py
// ============================================================================

const IMPL_SUFFIX: &str = "_Impl_";

/// Type parameters of the std's generic abstracts (`abstracts.STD_TYPE_PARAMS`).
fn std_type_params(module: &str) -> usize {
    match module {
        "haxe.Rest" => 1,
        "haxe.ds.Map" | "haxe.ds.HashMap" => 2,
        "haxe.ds.Vector" | "haxe.ds.ReadOnlyArray" | "haxe.DynamicAccess" | "hl.Ref" => 1,
        _ => 0,
    }
}

/// Bytecode names of the std's types (`stdlib/types.py` keys). Used by
/// `abstracts._abstract`'s `owner in STD_TYPES` check.
const STD_TYPES: &[&str] = &[
    "Any",
    "Array",
    "ArrayAccess",
    "Bool",
    "Class",
    "Date",
    "DateTools",
    "Dynamic",
    "EReg",
    "Enum",
    "EnumValue",
    "Float",
    "IMap",
    "Int",
    "IntIterator",
    "Iterable",
    "Iterator",
    "KeyValueIterable",
    "KeyValueIterator",
    "Lambda",
    "List",
    "Map",
    "Math",
    "Null",
    "Reflect",
    "Single",
    "Std",
    "String",
    "StringBuf",
    "StringTools",
    "Sys",
    "SysError",
    "Type",
    "UInt",
    "UnicodeString",
    "ValueType",
    "Void",
    "Xml",
    "XmlType",
    "_EReg.ERegValue",
    "_Std.Rand",
    "haxe.CallStack",
    "haxe.Constructible",
    "haxe.DynamicAccess",
    "haxe.EntryPoint",
    "haxe.EnumFlags",
    "haxe.EnumTools",
    "haxe.EnumValueTools",
    "haxe.Exception",
    "haxe.FlatEnum",
    "haxe.Function",
    "haxe.Http",
    "haxe.IMap",
    "haxe.Int32",
    "haxe.Int64",
    "haxe.Int64Helper",
    "haxe.Json",
    "haxe.Log",
    "haxe.MainEvent",
    "haxe.MainLoop",
    "haxe.NativeStackTrace",
    "haxe.NotVoid",
    "haxe.PosInfos",
    "haxe.Resource",
    "haxe.Rest",
    "haxe.Serializer",
    "haxe.StackItem",
    "haxe.Symbol",
    "haxe.SysTools",
    "haxe.Template",
    "haxe.Timer",
    "haxe.TypeResolver",
    "haxe.Ucs2",
    "haxe.Unserializer",
    "haxe.Utf8",
    "haxe.ValueException",
    "haxe._EntryPoint.Lock",
    "haxe._EntryPoint.Mutex",
    "haxe._EntryPoint.Thread",
    "haxe._Int64.__Int64",
    "haxe._Int64.___Int64",
    "haxe._Resource.ResourceContent",
    "haxe._Rest.NativeRest",
    "haxe._Template.ExprToken",
    "haxe._Template.TemplateExpr",
    "haxe._Template.Token",
    "haxe._Unserializer.DefaultResolver",
    "haxe._Unserializer.NullResolver",
    "haxe.atomic.AtomicBool",
    "haxe.atomic.AtomicInt",
    "haxe.atomic.AtomicObject",
    "haxe.crypto.Adler32",
    "haxe.crypto.Base64",
    "haxe.crypto.BaseCode",
    "haxe.crypto.Crc32",
    "haxe.crypto.HashMethod",
    "haxe.crypto.Hmac",
    "haxe.crypto.Md5",
    "haxe.crypto.Sha1",
    "haxe.crypto.Sha224",
    "haxe.crypto.Sha256",
    "haxe.display.ClassFieldOccurrence",
    "haxe.display.ClassFieldOrigin",
    "haxe.display.ClassFieldOriginKind",
    "haxe.display.CompletionItemResolveParams",
    "haxe.display.CompletionItemResolveResult",
    "haxe.display.CompletionMode",
    "haxe.display.CompletionModeKind",
    "haxe.display.CompletionParams",
    "haxe.display.CompletionResponse",
    "haxe.display.CompletionResult",
    "haxe.display.ConfigureParams",
    "haxe.display.ConfigurePrintParams",
    "haxe.display.ContextParams",
    "haxe.display.Define",
    "haxe.display.DefinesParams",
    "haxe.display.DefinesResult",
    "haxe.display.DeterminePackageResult",
    "haxe.display.Diagnostic",
    "haxe.display.DiagnosticKind",
    "haxe.display.DiagnosticRelatedInformation",
    "haxe.display.DiagnosticSeverity",
    "haxe.display.DiagnosticsParams",
    "haxe.display.DiagnosticsResult",
    "haxe.display.DisplayItem",
    "haxe.display.DisplayItemKind",
    "haxe.display.DisplayItemOccurrence",
    "haxe.display.DisplayLiteral",
    "haxe.display.DisplayLocal",
    "haxe.display.DisplayMethods",
    "haxe.display.DisplayModuleType",
    "haxe.display.DisplayModuleTypeKind",
    "haxe.display.DisplayModuleTypeParameter",
    "haxe.display.EnumFieldOccurrence",
    "haxe.display.EnumFieldOrigin",
    "haxe.display.EnumFieldOriginKind",
    "haxe.display.FieldCompletionSubject",
    "haxe.display.FieldResolution",
    "haxe.display.FileParams",
    "haxe.display.FindReferencesKind",
    "haxe.display.FindReferencesParams",
    "haxe.display.FsPath",
    "haxe.display.GotoDefinitionResult",
    "haxe.display.GotoTypeDefinitionResult",
    "haxe.display.HaxeContextMemoryResult",
    "haxe.display.HaxeMemoryResult",
    "haxe.display.HaxeModuleMemoryResult",
    "haxe.display.HaxeNotificationMethod",
    "haxe.display.HaxeRequestMethod",
    "haxe.display.HaxeResponseErrorData",
    "haxe.display.HaxeResponseErrorSeverity",
    "haxe.display.HaxeServerContext",
    "haxe.display.HoverDisplayItemOccurence",
    "haxe.display.HoverExpectedNameKind",
    "haxe.display.HoverResult",
    "haxe.display.ImportStatus",
    "haxe.display.InitializeParams",
    "haxe.display.InitializeResult",
    "haxe.display.JsonAbstract",
    "haxe.display.JsonAbstractBinop",
    "haxe.display.JsonAbstractCast",
    "haxe.display.JsonAbstractUnop",
    "haxe.display.JsonAnon",
    "haxe.display.JsonAnonStatus",
    "haxe.display.JsonAnonStatusKind",
    "haxe.display.JsonBinop",
    "haxe.display.JsonBinopKind",
    "haxe.display.JsonClass",
    "haxe.display.JsonClassField",
    "haxe.display.JsonClassFieldReference",
    "haxe.display.JsonClassFieldScope",
    "haxe.display.JsonClassFields",
    "haxe.display.JsonClassKind",
    "haxe.display.JsonClassKindKind",
    "haxe.display.JsonDoc",
    "haxe.display.JsonEnum",
    "haxe.display.JsonEnumField",
    "haxe.display.JsonEnumFields",
    "haxe.display.JsonExpr",
    "haxe.display.JsonFieldKind",
    "haxe.display.JsonFieldKindKind",
    "haxe.display.JsonFunctionArgument",
    "haxe.display.JsonFunctionSignature",
    "haxe.display.JsonMetadata",
    "haxe.display.JsonMetadataEntry",
    "haxe.display.JsonMethodKind",
    "haxe.display.JsonModule",
    "haxe.display.JsonModulePath",
    "haxe.display.JsonModuleType",
    "haxe.display.JsonModuleTypeKind",
    "haxe.display.JsonModuleTypes",
    "haxe.display.JsonPackagePath",
    "haxe.display.JsonPos",
    "haxe.display.JsonServerFile",
    "haxe.display.JsonStaticFieldPath",
    "haxe.display.JsonTConstant",
    "haxe.display.JsonTConstantKind",
    "haxe.display.JsonTExpr",
    "haxe.display.JsonTodo",
    "haxe.display.JsonType",
    "haxe.display.JsonTypeKind",
    "haxe.display.JsonTypeParameter",
    "haxe.display.JsonTypeParameters",
    "haxe.display.JsonTypePath",
    "haxe.display.JsonTypePathWithParams",
    "haxe.display.JsonTypedef",
    "haxe.display.JsonTypes",
    "haxe.display.JsonUnop",
    "haxe.display.JsonVarAccess",
    "haxe.display.JsonVarAccessKind",
    "haxe.display.Keyword",
    "haxe.display.KeywordKind",
    "haxe.display.Literal",
    "haxe.display.LocalOrigin",
    "haxe.display.Location",
    "haxe.display.Metadata",
    "haxe.display.MetadataParams",
    "haxe.display.MetadataResult",
    "haxe.display.MetadataTarget",
    "haxe.display.Methods",
    "haxe.display.MissingField",
    "haxe.display.MissingFieldCause",
    "haxe.display.MissingFieldCauseKind",
    "haxe.display.MissingFieldDiagnostic",
    "haxe.display.MissingFieldDiagnostics",
    "haxe.display.Module",
    "haxe.display.ModuleId",
    "haxe.display.ModuleParams",
    "haxe.display.NoData",
    "haxe.display.Package",
    "haxe.display.PatternCompletion",
    "haxe.display.Platform",
    "haxe.display.Position",
    "haxe.display.PositionParams",
    "haxe.display.Range",
    "haxe.display.Response",
    "haxe.display.ServerMethods",
    "haxe.display.SignatureHelpParams",
    "haxe.display.SignatureHelpResult",
    "haxe.display.SignatureInformation",
    "haxe.display.SignatureItem",
    "haxe.display.SignatureItemKind",
    "haxe.display.StructExtensionCompletion",
    "haxe.display.Timer",
    "haxe.display.ToplevelCompletion",
    "haxe.display.TypeParams",
    "haxe.display.UnresolvedIdentifierSuggestion",
    "haxe.display.Version",
    "haxe.ds.ArraySort",
    "haxe.ds.BalancedTree",
    "haxe.ds.Either",
    "haxe.ds.EnumValueMap",
    "haxe.ds.GenericCell",
    "haxe.ds.GenericStack",
    "haxe.ds.HashMap",
    "haxe.ds.IntMap",
    "haxe.ds.List",
    "haxe.ds.ListSort",
    "haxe.ds.Map",
    "haxe.ds.ObjectMap",
    "haxe.ds.Option",
    "haxe.ds.ReadOnlyArray",
    "haxe.ds.StringMap",
    "haxe.ds.TreeNode",
    "haxe.ds.Vector",
    "haxe.ds.WeakMap",
    "haxe.ds._GenericStack.GenericStackIterator",
    "haxe.ds._HashMap.HashMapData",
    "haxe.ds._List.ListIterator",
    "haxe.ds._List.ListKeyValueIterator",
    "haxe.ds._List.ListNode",
    "haxe.ds._StringMap.StringMapKeysIterator",
    "haxe.ds._Vector.VectorData",
    "haxe.exceptions.ArgumentException",
    "haxe.exceptions.NotImplementedException",
    "haxe.exceptions.PosException",
    "haxe.extern.AsVar",
    "haxe.extern.EitherType",
    "haxe.extern.Rest",
    "haxe.format.JsonParser",
    "haxe.format.JsonPrinter",
    "haxe.http.HttpBase",
    "haxe.http.HttpJs",
    "haxe.http.HttpMethod",
    "haxe.http.HttpNodeJs",
    "haxe.http.HttpStatus",
    "haxe.http._HttpBase.StringKeyValue",
    "haxe.io.ArrayBufferView",
    "haxe.io.ArrayBufferViewData",
    "haxe.io.ArrayBufferViewImpl",
    "haxe.io.BufferInput",
    "haxe.io.Bytes",
    "haxe.io.BytesBuffer",
    "haxe.io.BytesData",
    "haxe.io.BytesDataAbstract",
    "haxe.io.BytesDataImpl",
    "haxe.io.BytesInput",
    "haxe.io.BytesOutput",
    "haxe.io.Encoding",
    "haxe.io.Eof",
    "haxe.io.Error",
    "haxe.io.FPHelper",
    "haxe.io.Float32Array",
    "haxe.io.Float32ArrayData",
    "haxe.io.Float64Array",
    "haxe.io.Float64ArrayData",
    "haxe.io.Input",
    "haxe.io.Int32Array",
    "haxe.io.Int32ArrayData",
    "haxe.io.Mime",
    "haxe.io.Output",
    "haxe.io.Path",
    "haxe.io.Scheme",
    "haxe.io.StringInput",
    "haxe.io.UInt16Array",
    "haxe.io.UInt16ArrayData",
    "haxe.io.UInt32Array",
    "haxe.io.UInt32ArrayData",
    "haxe.io.UInt8Array",
    "haxe.io.UInt8ArrayData",
    "haxe.iterators.ArrayIterator",
    "haxe.iterators.ArrayKeyValueIterator",
    "haxe.iterators.DynamicAccessIterator",
    "haxe.iterators.DynamicAccessKeyValueIterator",
    "haxe.iterators.HashMapKeyValueIterator",
    "haxe.iterators.MapKeyValueIterator",
    "haxe.iterators.RestIterator",
    "haxe.iterators.RestKeyValueIterator",
    "haxe.iterators.StringIterator",
    "haxe.iterators.StringIteratorUnicode",
    "haxe.iterators.StringKeyValueIterator",
    "haxe.iterators.StringKeyValueIteratorUnicode",
    "haxe.macro.AbstractFlag",
    "haxe.macro.AbstractType",
    "haxe.macro.Access",
    "haxe.macro.AnonStatus",
    "haxe.macro.AnonType",
    "haxe.macro.BaseType",
    "haxe.macro.Binop",
    "haxe.macro.CapturePolicy",
    "haxe.macro.Case",
    "haxe.macro.Catch",
    "haxe.macro.ClassField",
    "haxe.macro.ClassKind",
    "haxe.macro.ClassType",
    "haxe.macro.CompilationServer",
    "haxe.macro.Compiler",
    "haxe.macro.CompilerConfiguration",
    "haxe.macro.ComplexType",
    "haxe.macro.ComplexTypeTools",
    "haxe.macro.Constant",
    "haxe.macro.Context",
    "haxe.macro.ContextOptions",
    "haxe.macro.DefType",
    "haxe.macro.DefineDescription",
    "haxe.macro.DisplayKind",
    "haxe.macro.DisplayMode",
    "haxe.macro.EFieldKind",
    "haxe.macro.EnumField",
    "haxe.macro.EnumType",
    "haxe.macro.Error",
    "haxe.macro.ExampleJSGenerator",
    "haxe.macro.ExceptionsConfig",
    "haxe.macro.Expr",
    "haxe.macro.ExprArrayTools",
    "haxe.macro.ExprDef",
    "haxe.macro.ExprOf",
    "haxe.macro.ExprTools",
    "haxe.macro.Field",
    "haxe.macro.FieldAccess",
    "haxe.macro.FieldKind",
    "haxe.macro.FieldType",
    "haxe.macro.Format",
    "haxe.macro.Function",
    "haxe.macro.FunctionArg",
    "haxe.macro.FunctionKind",
    "haxe.macro.ImportExpr",
    "haxe.macro.ImportMode",
    "haxe.macro.IncludePosition",
    "haxe.macro.JSGenApi",
    "haxe.macro.MacroStringTools",
    "haxe.macro.MacroType",
    "haxe.macro.Message",
    "haxe.macro.MetaAccess",
    "haxe.macro.Metadata",
    "haxe.macro.MetadataDescription",
    "haxe.macro.MetadataEntry",
    "haxe.macro.MethodKind",
    "haxe.macro.ModuleCheckPolicy",
    "haxe.macro.ModuleType",
    "haxe.macro.NullSafetyMode",
    "haxe.macro.ObjectField",
    "haxe.macro.PackageRule",
    "haxe.macro.PlatformConfig",
    "haxe.macro.Position",
    "haxe.macro.PositionTools",
    "haxe.macro.Printer",
    "haxe.macro.QuoteStatus",
    "haxe.macro.Ref",
    "haxe.macro.StringLiteralKind",
    "haxe.macro.TComplexTypeTools",
    "haxe.macro.TConstant",
    "haxe.macro.TExprTools",
    "haxe.macro.TFunc",
    "haxe.macro.TMacroStringTools",
    "haxe.macro.TPositionTools",
    "haxe.macro.TTypeTools",
    "haxe.macro.TTypedExprTools",
    "haxe.macro.TVar",
    "haxe.macro.Type",
    "haxe.macro.TypeDefKind",
    "haxe.macro.TypeDefinition",
    "haxe.macro.TypeParam",
    "haxe.macro.TypeParamDecl",
    "haxe.macro.TypeParameter",
    "haxe.macro.TypePath",
    "haxe.macro.TypeTools",
    "haxe.macro.TypedExpr",
    "haxe.macro.TypedExprDef",
    "haxe.macro.TypedExprTools",
    "haxe.macro.Unop",
    "haxe.macro.Var",
    "haxe.macro.VarAccess",
    "haxe.macro.VarScope",
    "haxe.macro.VarScopingConfig",
    "haxe.macro.VarScopingFlags",
    "haxe.rtti.Abstractdef",
    "haxe.rtti.CType",
    "haxe.rtti.CTypeTools",
    "haxe.rtti.ClassField",
    "haxe.rtti.Classdef",
    "haxe.rtti.EnumField",
    "haxe.rtti.Enumdef",
    "haxe.rtti.FunctionArgument",
    "haxe.rtti.Meta",
    "haxe.rtti.MetaData",
    "haxe.rtti.Path",
    "haxe.rtti.PathParams",
    "haxe.rtti.Platforms",
    "haxe.rtti.Rights",
    "haxe.rtti.Rtti",
    "haxe.rtti.TypeApi",
    "haxe.rtti.TypeInfos",
    "haxe.rtti.TypeParams",
    "haxe.rtti.TypeRoot",
    "haxe.rtti.TypeTree",
    "haxe.rtti.Typedef",
    "haxe.rtti.XmlParser",
    "haxe.rtti._Meta.MetaObject",
    "haxe.xml.Access",
    "haxe.xml.Attrib",
    "haxe.xml.Check",
    "haxe.xml.Fast",
    "haxe.xml.Filter",
    "haxe.xml.Parser",
    "haxe.xml.Printer",
    "haxe.xml.Rule",
    "haxe.xml.XmlParserException",
    "haxe.xml._Access.AttribAccess",
    "haxe.xml._Access.HasAttribAccess",
    "haxe.xml._Access.HasNodeAccess",
    "haxe.xml._Access.NodeAccess",
    "haxe.xml._Access.NodeListAccess",
    "haxe.xml._Check.CheckResult",
    "haxe.xml._Parser.S",
    "haxe.zip.Compress",
    "haxe.zip.Entry",
    "haxe.zip.ExtraField",
    "haxe.zip.FlushMode",
    "haxe.zip.HuffTools",
    "haxe.zip.Huffman",
    "haxe.zip.InflateImpl",
    "haxe.zip.Reader",
    "haxe.zip.Tools",
    "haxe.zip.Uncompress",
    "haxe.zip.Writer",
    "haxe.zip._Compress.Deflater",
    "haxe.zip._InflateImpl.State",
    "haxe.zip._InflateImpl.Window",
    "haxe.zip._Uncompress.Inflater",
    "hl.Abstract",
    "hl.Api",
    "hl.Atomics",
    "hl.BaseType",
    "hl.Boot",
    "hl.Button",
    "hl.Bytes",
    "hl.BytesAccess",
    "hl.CArray",
    "hl.Class",
    "hl.CoreEnum",
    "hl.CoreType",
    "hl.DialogFlags",
    "hl.Enum",
    "hl.F32",
    "hl.F64",
    "hl.FileOptions",
    "hl.Format",
    "hl.Gc",
    "hl.GcFlag",
    "hl.I64",
    "hl.LoopResult",
    "hl.Mikktspace",
    "hl.NativeArray",
    "hl.NativeArrayIterator",
    "hl.NativeArrayKeyValueIterator",
    "hl.PixelFormat",
    "hl.Profile",
    "hl.Ref",
    "hl.Result",
    "hl.Sentinel",
    "hl.SentinelHandle",
    "hl.Symbol",
    "hl.TrackKind",
    "hl.Type",
    "hl.TypeKind",
    "hl.UI",
    "hl.UI16",
    "hl.UI8",
    "hl.WinHandle",
    "hl.WinLog",
    "hl.Window",
    "hl.types.ArrayAccess",
    "hl.types.ArrayBase",
    "hl.types.ArrayBytes",
    "hl.types.ArrayDyn",
    "hl.types.ArrayDynIterator",
    "hl.types.ArrayF32",
    "hl.types.ArrayF64",
    "hl.types.ArrayI32",
    "hl.types.ArrayObj",
    "hl.types.ArrayObjIterator",
    "hl.types.ArrayUI16",
    "hl.types.BytesIterator",
    "hl.types.BytesMap",
    "hl.types.BytesMapData",
    "hl.types.Int64Map",
    "hl.types.Int64MapData",
    "hl.types.IntMap",
    "hl.types.IntMapData",
    "hl.types.ObjectMap",
    "hl.types.ObjectMapData",
    "hl.uv.Event",
    "hl.uv.Fs",
    "hl.uv.Handle",
    "hl.uv.HandleData",
    "hl.uv.Loop",
    "hl.uv.LoopRunMode",
    "hl.uv.Stream",
    "hl.uv.Tcp",
    "sys.FileStat",
    "sys.FileSystem",
    "sys.Http",
    "sys.db.Connection",
    "sys.db.Mysql",
    "sys.db.ResultSet",
    "sys.db.Sqlite",
    "sys.db._Mysql.ConnectionHandler",
    "sys.db._Mysql.MysqlConnection",
    "sys.db._Mysql.MysqlParams",
    "sys.db._Mysql.MysqlResultSet",
    "sys.db._Mysql.ResultHandler",
    "sys.db._Sqlite.SqliteConnection",
    "sys.db._Sqlite.SqliteConnectionHandle",
    "sys.db._Sqlite.SqliteLib",
    "sys.db._Sqlite.SqliteResultHandle",
    "sys.db._Sqlite.SqliteResultSet",
    "sys.io.File",
    "sys.io.FileHandle",
    "sys.io.FileInput",
    "sys.io.FileOutput",
    "sys.io.FileSeek",
    "sys.io.Process",
    "sys.io._Process.ProcessHandle",
    "sys.io._Process.Stdin",
    "sys.io._Process.Stdout",
    "sys.net.Address",
    "sys.net.Host",
    "sys.net.Socket",
    "sys.net.SocketHandle",
    "sys.net.UdpSocket",
    "sys.net._Socket.SocketInput",
    "sys.net._Socket.SocketOutput",
    "sys.ssl.Certificate",
    "sys.ssl.CertificatePtr",
    "sys.ssl.Config",
    "sys.ssl.Context",
    "sys.ssl.Digest",
    "sys.ssl.DigestAlgorithm",
    "sys.ssl.Key",
    "sys.ssl.KeyPtr",
    "sys.ssl.Lib",
    "sys.ssl.SNICbResult",
    "sys.ssl.Socket",
    "sys.ssl._Context.ConfigPtr",
    "sys.ssl._Context.ContextPtr",
    "sys.ssl._Socket.SocketInput",
    "sys.ssl._Socket.SocketOutput",
    "sys.thread.Condition",
    "sys.thread.Deque",
    "sys.thread.ElasticThreadPool",
    "sys.thread.EventHandler",
    "sys.thread.EventLoop",
    "sys.thread.FixedThreadPool",
    "sys.thread.IThreadPool",
    "sys.thread.Lock",
    "sys.thread.LockHandle",
    "sys.thread.Mutex",
    "sys.thread.NextEventTime",
    "sys.thread.NoEventLoopException",
    "sys.thread.Semaphore",
    "sys.thread.Thread",
    "sys.thread.ThreadPoolException",
    "sys.thread.Tls",
    "sys.thread._ElasticThreadPool.Worker",
    "sys.thread._EventLoop.RegularEvent",
    "sys.thread._FixedThreadPool.ShutdownException",
    "sys.thread._FixedThreadPool.Worker",
    "sys.thread._Thread.HaxeThread",
    "sys.thread._Thread.ThreadHandle",
    "sys.thread._Thread.ThreadImpl",
    "haxe._Int64.___Int64",
    "haxe.io.BytesDataImpl",
    "sys.thread._EventLoop.RegularEvent",
    "sys.thread._Thread.HaxeThread",
];

/// An abstract recovered from its `_Impl_` class (`abstracts.Abstract`).
#[derive(Debug, Clone)]
pub struct AbstractInfo {
    /// Type index of the `$Name_Impl_` class holding the members.
    pub obj_ti: usize,
    /// Path other code reaches the abstract by (`pkg._Module.Name`).
    pub path: String,
    /// Name the declaration is written with.
    pub declared: String,
    /// The wrapped type (`from T to T`), `None` when no member takes or
    /// builds one (renders `Dynamic`).
    pub underlying: Option<RefType>,
    /// Instance methods (take the value as leading argument), by findex.
    pub instance: Vec<RefFun>,
    /// The constructor (`_new`), by findex.
    pub constructor: Option<RefFun>,
    /// Instance properties by name, sorted.
    pub properties: Vec<PropertyInfo>,
    /// Whether the abstract is the std's.
    pub std: bool,
}

impl AbstractInfo {
    /// Last segment of `path`.
    pub fn name(&self) -> &str {
        self.path.rsplit('.').next().unwrap_or(&self.path)
    }

    /// Source path of the module declaring the abstract (`pkg.Module`).
    pub fn module(&self) -> String {
        let prefix = self.path.rfind('.').map(|i| &self.path[..i]).unwrap_or("");
        let (package, module) = match prefix.rfind('.') {
            Some(i) => (&prefix[..i], &prefix[i + 1..]),
            None => ("", prefix),
        };
        let module = module.strip_prefix('_').unwrap_or(module);
        if package.is_empty() {
            module.to_string()
        } else {
            format!("{package}.{module}")
        }
    }

    /// Type arguments a std generic abstract is annotated with (`<Dynamic>`).
    pub fn type_args(&self) -> String {
        let count = if self.std { std_type_params(&self.module()) } else { 0 };
        if count == 0 {
            String::new()
        } else {
            format!("<{}>", vec!["Dynamic"; count].join(", "))
        }
    }

    /// The property `findex` reads (`false`) or writes (`true`), if an accessor.
    pub fn accessor(&self, findex: RefFun) -> Option<(&PropertyInfo, bool)> {
        for p in &self.properties {
            if p.getter == Some(findex) {
                return Some((p, false));
            }
            if p.setter == Some(findex) {
                return Some((p, true));
            }
        }
        None
    }
}

/// A property of an abstract, read and written through its accessors
/// (`abstracts.Property`).
#[derive(Debug, Clone)]
pub struct PropertyInfo {
    pub name: String,
    pub ty: RefType,
    pub getter: Option<RefFun>,
    pub setter: Option<RefFun>,
}

/// `abstracts._takes_this`: whether a member's leading argument is the value.
/// Older Haxe leaves it out of the debug names of the parameters (one argument
/// more than named parameters); newer Haxe names it `this`.
fn takes_this(code: &Bytecode, func: &Function, arg_count: usize) -> bool {
    let (Some(assigns), Some(_)) = (&func.assigns, &func.debug_info) else {
        return false;
    };
    if arg_count == 0 {
        return false;
    }
    // `assigns` entries are (name, opcode index); parameters carry index 0.
    let mut names: Vec<String> = assigns
        .iter()
        .filter(|(_, pos)| *pos == 0)
        .map(|(s, _)| name_of(code, *s))
        .collect();
    if names.first().is_some_and(|n| n == "this") {
        return true;
    }
    names.sort();
    names.dedup();
    names.len() == arg_count - 1
}

struct AbsBuilder {
    path: String,
    declared: String,
    underlying: Option<RefType>,
    instance: Vec<RefFun>,
    constructor: Option<RefFun>,
    getters: BTreeMap<String, (RefFun, RefType)>,
    setters: BTreeMap<String, (RefFun, RefType)>,
    method_names: HashSet<String>,
    std: bool,
}

fn abstract_candidate(code: &Bytecode, _ti: usize, obj: &TypeObj) -> Option<AbsBuilder> {
    let name = name_of(code, obj.name);
    // Members are bindings of the static half, `$Name_Impl_`.
    let last = name.rsplit('.').next().unwrap_or("");
    if !name.ends_with(IMPL_SUFFIX) || !last.starts_with('$') {
        return None;
    }
    // A module's main type is never an abstract beside a class of the same
    // name: such an `_Impl_` is another type's.
    let (module, impl_part) = name.rsplit_once('.').unwrap_or(("", name.as_str()));
    let owner_module = module.rsplit('.').next().unwrap_or("");
    let short = impl_part
        .trim_start_matches('$')
        .strip_suffix(IMPL_SUFFIX)
        .unwrap_or(impl_part);
    if owner_module == format!("_{short}") {
        let prefix = module.rfind('.').map(|i| &module[..i]).unwrap_or("");
        let main = if prefix.is_empty() {
            short.to_string()
        } else {
            format!("{prefix}.{short}")
        };
        let main = main.strip_prefix('.').unwrap_or(&main).to_string();
        let clash = code.types.iter().any(|t| {
            t.get_type_obj()
                .is_some_and(|o| name_of(code, o.name) == main)
        });
        if clash {
            return None;
        }
    }
    let path = if module.is_empty() {
        short.to_string()
    } else {
        format!("{module}.{short}")
    };

    // Collect the bound functions.
    let mut functions: Vec<RefFun> = Vec::new();
    for (_, &findex) in &obj.bindings {
        if fun_at(code, findex).is_some() {
            functions.push(findex);
        }
    }

    // The std isn't recompiled from decompiled output; its abstracts keep their
    // API, and the project's code names them by it.
    let mut std = !functions.is_empty() && functions.iter().all(|&f| is_std_fun(code, f));
    if !std {
        // owner module in bytecode form (`pkg._Module` -> `pkg.Module`)
        let owner = if let Some(i) = module.rfind('.') {
            let pkg = &module[..i];
            let mraw = &module[i + 1..];
            let m = mraw.strip_prefix('_').unwrap_or(mraw);
            if pkg.is_empty() {
                m.to_string()
            } else {
                format!("{pkg}.{m}")
            }
        } else {
            module.strip_prefix('_').unwrap_or(module).to_string()
        };
        std = STD_TYPES.contains(&owner.as_str());
    }

    let mut b = AbsBuilder {
        path,
        declared: String::new(),
        underlying: None,
        instance: Vec::new(),
        constructor: None,
        getters: BTreeMap::new(),
        setters: BTreeMap::new(),
        method_names: HashSet::new(),
        std,
    };

    for &findex in &functions {
        let Some(func) = fun_at(code, findex) else { continue };
        // crashlink: `isinstance(signature, Fun)` — skip non-function sigs.
        if !matches!(&code[func.t], Type::Fun(_)) {
            continue;
        }
        let sig = func.ty(code);
        let method = partial_name(code, findex);
        if method == "_new" {
            b.constructor = Some(findex);
            b.underlying = Some(sig.ret);
            continue;
        }
        if !takes_this(code, func, sig.args.len()) {
            continue;
        }
        b.instance.push(findex);
        if b.underlying.is_none() && !sig.args.is_empty() {
            b.underlying = Some(sig.args[0]);
        }
        if method.starts_with("get_") && sig.args.len() == 1 {
            b.getters.insert(method[4..].to_string(), (findex, sig.ret));
        } else if method.starts_with("set_")
            && sig.args.len() == 2
            && code[sig.ret] == code[sig.args[1]]
        {
            // A setter returns the value it took; `@:op(A += B) set_add` doesn't.
            b.setters
                .insert(method[4..].to_string(), (findex, sig.args[1]));
        }
    }
    for f in &functions {
        b.method_names.insert(partial_name(code, *f));
    }

    // declared = destaticify(name) minus `_Impl_`
    let d = destaticify(&name);
    b.declared = d.strip_suffix(IMPL_SUFFIX).unwrap_or(&d).to_string();

    Some(b)
}

fn build_abstracts(
    code: &Bytecode,
) -> (
    Vec<AbstractInfo>,
    HashMap<usize, usize>,
    HashMap<usize, usize>,
) {
    let mut abstracts: Vec<AbstractInfo> = Vec::new();
    let mut by_obj_ti: HashMap<usize, usize> = HashMap::new();
    let mut by_findex: HashMap<usize, usize> = HashMap::new();

    for (ti, t) in code.types.iter().enumerate() {
        let Some(obj) = t.get_type_obj() else { continue };
        let Some(b) = abstract_candidate(code, ti, obj) else {
            continue;
        };
        let idx = abstracts.len();
        // properties
        let mut properties = Vec::new();
        let names: BTreeSet<String> = b
            .getters
            .keys()
            .chain(b.setters.keys())
            .cloned()
            .collect();
        for prop in names {
            if b.method_names.contains(&prop) {
                continue; // accessor pair's name is a method's: no property
            }
            let g = b.getters.get(&prop);
            let s = b.setters.get(&prop);
            if let (Some((_, gt)), Some((_, st))) = (g, s) {
                if code[*gt] != code[*st] {
                    continue; // accessors disagree on the type
                }
            }
            let ty = g.map(|(_, t)| *t).or_else(|| s.map(|(_, t)| *t)).unwrap();
            properties.push(PropertyInfo {
                name: prop,
                ty,
                getter: g.map(|(f, _)| *f),
                setter: s.map(|(f, _)| *f),
            });
        }
        let info = AbstractInfo {
            obj_ti: ti,
            path: b.path,
            declared: b.declared,
            underlying: b.underlying,
            instance: b.instance,
            constructor: b.constructor,
            properties,
            std: b.std,
        };
        abstracts.push(info);
        // by_obj: the `_Impl_` class and its dynamic half (if any).
        by_obj_ti.insert(ti, idx);
        if let Some(dti) = dynamic_ti(code, ti) {
            if dti != ti {
                by_obj_ti.insert(dti, idx);
            }
        }
        for (_, &findex) in &obj.bindings {
            by_findex.insert(findex.0, idx);
        }
    }
    (abstracts, by_obj_ti, by_findex)
}

// ============================================================================
// typeinit.py
// ============================================================================

/// An interface recovered from `Type.initClass` registration
/// (`typeinit.Interface`).
#[derive(Debug, Clone)]
pub struct InterfaceInfo {
    /// Type index of the static half (`$Name`).
    pub obj_ti: usize,
    /// Registered name (`pack.Name`).
    pub name: String,
    /// Type index of the virtual type a value of the interface has.
    pub virtual_ti: usize,
    /// Sorted member names of the virtual type (for equality across the
    /// image's un-deduplicated `Type::Virtual` entries).
    pub members: Vec<String>,
    /// Type indices of the implementing classes' instance halves.
    pub implementors: Vec<usize>,
    /// Indices into `ImageInfo::interfaces` of the interfaces it extends.
    pub parents: Vec<usize>,
}

impl InterfaceInfo {
    /// Every interface it extends, directly or not.
    pub fn ancestors(&self, interfaces: &[InterfaceInfo]) -> Vec<usize> {
        let mut found = Vec::new();
        let mut pending: Vec<usize> = self.parents.clone();
        while let Some(p) = pending.pop() {
            if found.contains(&p) {
                continue;
            }
            found.push(p);
            pending.extend(interfaces[p].parents.iter().copied());
        }
        found
    }
}

/// The per-image recovered tables (`typeinit.Registry` + `abstracts._Index` +
/// `interfaces._Result` + `metadata.recover`).
pub struct ImageInfo {
    pub abstracts: Vec<AbstractInfo>,
    /// `TypeObj` address -> index in `code.types`.
    pub obj_index: HashMap<usize, usize>,
    /// abstract index by `TypeObj` address (both halves).
    pub abstract_by_obj: HashMap<usize, usize>,
    /// abstract index by findex.
    pub abstract_by_findex: HashMap<usize, usize>,
    /// interface index by static-half type index.
    pub interface_by_static: HashMap<usize, usize>,
    /// interface indices implemented by instance-half type index.
    pub implements: HashMap<usize, Vec<usize>>,
    /// Canonical interface records.
    pub interfaces: Vec<InterfaceInfo>,
    /// `@:` metadata by registered type name.
    pub metadata: HashMap<String, Meta>,
    /// Per-function interface-typed-value analysis (interfaces.py `_Result`).
    named: HashMap<NodeKey, Option<usize>>,
    webs: HashMap<usize, Webs>,
    nargs: HashMap<usize, usize>,
}

static CACHE: OnceLock<Mutex<HashMap<usize, Arc<ImageInfo>>>> = OnceLock::new();

/// The recovered image tables, computed once per `Bytecode`.
pub fn image(code: &Bytecode) -> Arc<ImageInfo> {
    let key = code as *const Bytecode as usize;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(img) = cache.lock().unwrap().get(&key) {
        return Arc::clone(img);
    }
    let img = Arc::new(compute_image(code));
    cache.lock().unwrap().insert(key, Arc::clone(&img));
    img
}

fn compute_image(code: &Bytecode) -> ImageInfo {
    let (abstracts, abstract_by_obj_ti, abstract_by_findex) = build_abstracts(code);
    let obj_index = obj_index_map(code);
    // Remap ti-keyed maps to obj-address keys.
    let mut abstract_by_obj = HashMap::new();
    for (ti, &ai) in &abstract_by_obj_ti {
        if let Some(o) = code.types[*ti].get_type_obj() {
            abstract_by_obj.insert(o as *const TypeObj as usize, ai);
        }
    }

    let registry = read_typeinit(code);
    let mut interfaces: Vec<InterfaceInfo> = Vec::new();
    let mut interface_by_static: HashMap<usize, usize> = HashMap::new();
    let mut implements: HashMap<usize, Vec<usize>> = HashMap::new();
    for raw in registry {
        let idx = interfaces.len();
        let mut members: Vec<String> = match &code.types[raw.virtual_ti] {
            Type::Virtual { fields } => fields.iter().map(|f| name_of(code, f.name)).collect(),
            _ => Vec::new(),
        };
        members.sort();
        members.dedup();
        let info = InterfaceInfo {
            obj_ti: raw.obj_ti,
            name: raw.name,
            virtual_ti: raw.virtual_ti,
            members,
            implementors: raw.implementors.clone(),
            parents: Vec::new(),
        };
        interface_by_static.insert(raw.obj_ti, idx);
        for &imp in &raw.implementors {
            implements.entry(imp).or_default().push(idx);
        }
        interfaces.push(info);
    }
    link_parents(&mut interfaces);

    let metadata = recover_metadata(code);
    let iface = compute_interfaces_full(
        code,
        &interfaces,
        &implements,
        &abstracts,
        &abstract_by_findex,
        &obj_index,
    );
    ImageInfo {
        abstracts,
        obj_index,
        abstract_by_obj,
        abstract_by_findex,
        interface_by_static,
        implements,
        interfaces,
        metadata,
        named: iface.named,
        webs: iface.webs,
        nargs: iface.nargs,
    }
}

// ============================================================================
// typeinit._read
// ============================================================================

struct RawInterface {
    obj_ti: usize,
    name: String,
    virtual_ti: usize,
    implementors: Vec<usize>,
}

fn read_typeinit(code: &Bytecode) -> Vec<RawInterface> {
    let mut out: Vec<RawInterface> = Vec::new();
    let entry = match code.get(code.entrypoint) {
        FunPtr::Fun(f) => f,
        FunPtr::Native(_) => return out,
    };

    // register -> type index produced by `Type` ops
    let mut types: HashMap<u32, usize> = HashMap::new();
    // register -> string produced by `String` ops
    let mut strings: HashMap<u32, String> = HashMap::new();
    // register -> index into `out` of the last `initClass` result
    let mut registered: HashMap<u32, usize> = HashMap::new();
    // register -> element type indices appended by `SetArray`
    let mut arrays: HashMap<u32, Vec<usize>> = HashMap::new();

    for op in &entry.ops {
        match op {
            Opcode::Type { dst, ty } => {
                types.insert(dst.0, ty.0);
            }
            Opcode::String { dst, ptr } => {
                strings.insert(dst.0, code[*ptr].to_string());
            }
            Opcode::Call3 {
                dst,
                fun,
                arg0,
                arg1,
                arg2,
            } => {
                registered.remove(&dst.0);
                if qualified_name(code, *fun) != "$Type.initClass" {
                    continue;
                }
                let (Some(&st), Some(&it), Some(name)) = (
                    types.get(&arg0.0),
                    types.get(&arg1.0),
                    strings.get(&arg2.0),
                ) else {
                    continue;
                };
                let is_static_obj = matches!(code.types[st], Type::Obj(_) | Type::Struct(_));
                if !is_static_obj || !matches!(code.types[it], Type::Virtual { .. }) {
                    continue;
                }
                out.push(RawInterface {
                    obj_ti: st,
                    name: name.clone(),
                    virtual_ti: it,
                    implementors: Vec::new(),
                });
                registered.insert(dst.0, out.len() - 1);
            }
            Opcode::Call0 { dst, .. }
            | Opcode::Call1 { dst, .. }
            | Opcode::Call2 { dst, .. }
            | Opcode::Call4 { dst, .. }
            | Opcode::CallN { dst, .. }
            | Opcode::CallMethod { dst, .. }
            | Opcode::CallThis { dst, .. }
            | Opcode::CallClosure { dst, .. } => {
                arrays.insert(dst.0, Vec::new());
            }
            Opcode::SetArray { array, src, .. } => {
                if let Some(list) = arrays.get_mut(&array.0) {
                    if let Some(&ti) = types.get(&src.0) {
                        list.push(ti);
                    }
                }
            }
            Opcode::SetField { obj, field, src } => {
                let Some(&ii) = registered.get(&obj.0) else { continue };
                // The register's declared type gives the object holding the field.
                let Some(reg_ty) = entry.regs.get(obj.0 as usize).copied() else {
                    continue;
                };
                let Some(holder) = reg_ty.as_obj(code) else { continue };
                let fname = holder
                    .fields
                    .get(field.0)
                    .map(|f| name_of(code, f.name))
                    .unwrap_or_default();
                if fname != "__implementedBy__" {
                    continue;
                }
                if let Some(list) = arrays.get(&src.0) {
                    for &ti in list {
                        if matches!(code.types[ti], Type::Obj(_) | Type::Struct(_)) {
                            out[ii].implementors.push(ti);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// `typeinit._link_parents`: `B` extends `A` when every class implementing `B`
/// implements `A` and `A`'s members are among `B`'s. Two interfaces that are
/// each other's match are left unrelated.
fn link_parents(interfaces: &mut [InterfaceInfo]) {
    let n = interfaces.len();
    let members: Vec<HashSet<&str>> = interfaces
        .iter()
        .map(|i| i.members.iter().map(|s| s.as_str()).collect())
        .collect();
    let classes: Vec<HashSet<usize>> = interfaces
        .iter()
        .map(|i| i.implementors.iter().copied().collect())
        .collect();
    let mut candidates: Vec<Vec<usize>> = vec![Vec::new(); n];
    for child in 0..n {
        if interfaces[child].implementors.is_empty() {
            continue;
        }
        for parent in 0..n {
            if parent == child {
                continue;
            }
            if members[parent].is_subset(&members[child])
                && classes[child].is_subset(&classes[parent])
                && (members[parent] != members[child] || classes[child] != classes[parent])
            {
                candidates[child].push(parent);
            }
        }
    }
    for child in 0..n {
        let found = candidates[child].clone();
        // Direct parents only: drop one another candidate already extends.
        let mut parents = Vec::new();
        'outer: for &parent in &found {
            for &other in &found {
                if other != parent && candidates[other].contains(&parent) {
                    continue 'outer;
                }
            }
            parents.push(parent);
        }
        interfaces[child].parents = parents;
    }
}

// ============================================================================
// interfaces.py — per-function interface-typed value analysis
// ============================================================================

/// A location in a function: parameter/local register, return value, or a
/// named field slot. `NodeKey` is `(kind, a, b)`:
/// `R` = (0, findex, reg), `W` = (1, findex, web-root op index),
/// `Ret` = (2, findex, 0), `Field` = (3, owner type index, own-field slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeKey(pub u8, pub u32, pub u32);

pub(crate) const NODE_R: u8 = 0;
pub(crate) const NODE_W: u8 = 1;
const NODE_RET: u8 = 2;
const NODE_FIELD: u8 = 3;

fn node_r(findex: usize, reg: u32) -> NodeKey {
    NodeKey(NODE_R, findex as u32, reg)
}
fn node_ret(findex: usize) -> NodeKey {
    NodeKey(NODE_RET, findex as u32, 0)
}
fn node_field(owner_ti: usize, slot: usize) -> NodeKey {
    NodeKey(NODE_FIELD, owner_ti as u32, slot as u32)
}

/// crashlink `_Source`: another node, an interface index, or unknown origin.
#[derive(Debug, Clone, Copy)]
enum Source {
    Node(NodeKey),
    Iface(usize),
    Unknown,
}

/// `_DST_READ`: ops whose `dst` is also read.
fn op_reads_dst(op: &Opcode) -> bool {
    matches!(op, Opcode::Setref { .. } | Opcode::Incr { .. } | Opcode::Decr { .. })
}

/// Every `Reg` operand of an opcode, in field order (for `_reads`).
fn reg_operands(op: &Opcode, out: &mut Vec<u32>) {
    use Opcode::*;
    match op {
        // dst + one src
        Mov { dst, src }
        | ToDyn { dst, src }
        | ToSFloat { dst, src }
        | ToUFloat { dst, src }
        | ToInt { dst, src }
        | SafeCast { dst, src }
        | UnsafeCast { dst, src }
        | ToVirtual { dst, src }
        | Ref { dst, src }
        | Unref { dst, src }
        | RefData { dst, src }
        | Neg { dst, src }
        | Not { dst, src } => {
            out.push(dst.0);
            out.push(src.0);
        }
        // dst + two srcs (binary ops share the dst/src names with a/b)
        Add { dst, a, b, .. }
        | Sub { dst, a, b, .. }
        | Mul { dst, a, b, .. }
        | SDiv { dst, a, b, .. }
        | UDiv { dst, a, b, .. }
        | SMod { dst, a, b, .. }
        | UMod { dst, a, b, .. }
        | Shl { dst, a, b, .. }
        | SShr { dst, a, b, .. }
        | UShr { dst, a, b, .. }
        | And { dst, a, b, .. }
        | Or { dst, a, b, .. }
        | Xor { dst, a, b, .. } => {
            out.push(dst.0);
            out.push(a.0);
            out.push(b.0);
        }
        // dst only
        Int { dst, .. }
        | Float { dst, .. }
        | Bool { dst, .. }
        | Bytes { dst, .. }
        | String { dst, .. }
        | Null { dst, .. }
        | GetGlobal { dst, .. }
        | Type { dst, .. }
        | EnumAlloc { dst, .. }
        | New { dst }
        | Incr { dst }
        | Decr { dst }
        | StaticClosure { dst, .. }
        | Call0 { dst, .. } => out.push(dst.0),
        // dst + src
        GetType { dst, src }
        | GetTID { dst, src }
        | Call1 { dst, arg0: src, .. }
        | InstanceClosure { dst, obj: src, .. } => {
            out.push(dst.0);
            out.push(src.0);
        }
        // dst + two args
        Call2 { dst, arg0, arg1, .. } => {
            out.push(dst.0);
            out.push(arg0.0);
            out.push(arg1.0);
        }
        Call3 { dst, arg0, arg1, arg2, .. } => {
            out.push(dst.0);
            out.push(arg0.0);
            out.push(arg1.0);
            out.push(arg2.0);
        }
        Call4 { dst, arg0, arg1, arg2, arg3, .. } => {
            out.push(dst.0);
            out.push(arg0.0);
            out.push(arg1.0);
            out.push(arg2.0);
            out.push(arg3.0);
        }
        CallN { dst, args, .. } | CallMethod { dst, args, .. } => {
            out.push(dst.0);
            out.extend(args.iter().map(|r| r.0));
        }
        CallThis { dst, args, .. } => {
            out.push(dst.0);
            out.extend(args.iter().map(|r| r.0));
        }
        CallClosure { dst, fun, args, .. } => {
            out.push(dst.0);
            out.push(fun.0);
            out.extend(args.iter().map(|r| r.0));
        }
        VirtualClosure { dst, obj, field } => {
            out.push(dst.0);
            out.push(obj.0);
            out.push(field.0);
        }
        Field { dst, obj, .. } | DynGet { dst, obj, .. } => {
            out.push(dst.0);
            out.push(obj.0);
        }
        GetThis { dst, .. } => out.push(dst.0),
        SetGlobal { src, .. } | SetThis { src, .. } => out.push(src.0),
        SetField { obj, src, .. } | DynSet { obj, src, .. } => {
            out.push(obj.0);
            out.push(src.0);
        }
        JTrue { cond, .. } | JFalse { cond, .. } => out.push(cond.0),
        JNull { reg, .. } | JNotNull { reg, .. } => out.push(reg.0),
        JSLt { a, b, .. }
        | JSGte { a, b, .. }
        | JSGt { a, b, .. }
        | JSLte { a, b, .. }
        | JULt { a, b, .. }
        | JUGte { a, b, .. }
        | JNotLt { a, b, .. }
        | JNotGte { a, b, .. }
        | JEq { a, b, .. }
        | JNotEq { a, b, .. } => {
            out.push(a.0);
            out.push(b.0);
        }
        Ret { ret } => out.push(ret.0),
        Throw { exc } | Rethrow { exc } => out.push(exc.0),
        Switch { reg, .. } | NullCheck { reg } => out.push(reg.0),
        Trap { exc, .. } | EndTrap { exc } => out.push(exc.0),
        GetI8 { dst, bytes, index }
        | GetI16 { dst, bytes, index }
        | GetMem { dst, bytes, index }
        | GetArray { dst, array: bytes, index } => {
            out.push(dst.0);
            out.push(bytes.0);
            out.push(index.0);
        }
        SetI8 { bytes, index, src }
        | SetI16 { bytes, index, src }
        | SetMem { bytes, index, src }
        | SetArray { array: bytes, index, src } => {
            out.push(bytes.0);
            out.push(index.0);
            out.push(src.0);
        }
        ArraySize { dst, array } => {
            out.push(dst.0);
            out.push(array.0);
        }
        EnumIndex { dst, value } | EnumField { dst, value, .. } => {
            out.push(dst.0);
            out.push(value.0);
        }
        SetEnumField { value, src, .. } => {
            out.push(value.0);
            out.push(src.0);
        }
        MakeEnum { dst, args, .. } => {
            out.push(dst.0);
            out.extend(args.iter().map(|r| r.0));
        }
        Setref { dst, value } => {
            out.push(dst.0);
            out.push(value.0);
        }
        RefOffset { dst, reg, offset } => {
            out.push(dst.0);
            out.push(reg.0);
            out.push(offset.0);
        }
        Prefetch { value, .. } | Asm { reg: value, .. } => out.push(value.0),
        Label | Assert | Nop | JAlways { .. } => {}
    }
}

/// Registers an opcode reads (`interfaces._reads`).
fn reads_op(op: &Opcode) -> Vec<u32> {
    if matches!(op, Opcode::EndTrap { .. }) {
        return Vec::new();
    }
    let mut regs = Vec::new();
    reg_operands(op, &mut regs);
    // crashlink skips the `dst` *operand* (not every use of its register):
    // `Add { dst: r, a: r }` still reads `r` through `a`. `reg_operands` always
    // pushes the write register first.
    if !op_reads_dst(op) {
        if let Some(d) = writes_op(op) {
            if let Some(pos) = regs.iter().position(|&r| r == d) {
                regs.remove(pos);
            }
        }
    }
    regs
}

/// The register an opcode writes (`interfaces._writes`); `Setref` writes none.
fn writes_op(op: &Opcode) -> Option<u32> {
    if matches!(op, Opcode::Setref { .. }) {
        return None;
    }
    match op {
        Opcode::Mov { dst, .. }
        | Opcode::Int { dst, .. }
        | Opcode::Float { dst, .. }
        | Opcode::Bool { dst, .. }
        | Opcode::Bytes { dst, .. }
        | Opcode::String { dst, .. }
        | Opcode::Null { dst, .. }
        | Opcode::Add { dst, .. }
        | Opcode::Sub { dst, .. }
        | Opcode::Mul { dst, .. }
        | Opcode::SDiv { dst, .. }
        | Opcode::UDiv { dst, .. }
        | Opcode::SMod { dst, .. }
        | Opcode::UMod { dst, .. }
        | Opcode::Shl { dst, .. }
        | Opcode::SShr { dst, .. }
        | Opcode::UShr { dst, .. }
        | Opcode::And { dst, .. }
        | Opcode::Or { dst, .. }
        | Opcode::Xor { dst, .. }
        | Opcode::Neg { dst, .. }
        | Opcode::Not { dst, .. }
        | Opcode::Incr { dst }
        | Opcode::Decr { dst }
        | Opcode::Call0 { dst, .. }
        | Opcode::Call1 { dst, .. }
        | Opcode::Call2 { dst, .. }
        | Opcode::Call3 { dst, .. }
        | Opcode::Call4 { dst, .. }
        | Opcode::CallN { dst, .. }
        | Opcode::CallMethod { dst, .. }
        | Opcode::CallThis { dst, .. }
        | Opcode::CallClosure { dst, .. }
        | Opcode::StaticClosure { dst, .. }
        | Opcode::InstanceClosure { dst, .. }
        | Opcode::VirtualClosure { dst, .. }
        | Opcode::GetGlobal { dst, .. }
        | Opcode::Field { dst, .. }
        | Opcode::GetThis { dst, .. }
        | Opcode::DynGet { dst, .. }
        | Opcode::ToDyn { dst, .. }
        | Opcode::ToSFloat { dst, .. }
        | Opcode::ToUFloat { dst, .. }
        | Opcode::ToInt { dst, .. }
        | Opcode::SafeCast { dst, .. }
        | Opcode::UnsafeCast { dst, .. }
        | Opcode::ToVirtual { dst, .. }
        | Opcode::GetI8 { dst, .. }
        | Opcode::GetI16 { dst, .. }
        | Opcode::GetMem { dst, .. }
        | Opcode::GetArray { dst, .. }
        | Opcode::ArraySize { dst, .. }
        | Opcode::Type { dst, .. }
        | Opcode::GetType { dst, .. }
        | Opcode::GetTID { dst, .. }
        | Opcode::Ref { dst, .. }
        | Opcode::Unref { dst, .. }
        | Opcode::MakeEnum { dst, .. }
        | Opcode::EnumAlloc { dst, .. }
        | Opcode::EnumIndex { dst, .. }
        | Opcode::EnumField { dst, .. }
        | Opcode::RefData { dst, .. }
        | Opcode::RefOffset { dst, .. }
        | Opcode::Prefetch { value: dst, .. } => Some(dst.0),
        _ => None,
    }
}

/// Successor op indices (`_successors`).
fn successors(ops: &[Opcode], i: usize) -> Vec<usize> {
    let op = &ops[i];
    let n = ops.len() as i64;
    let mut found: Vec<i64> = Vec::new();
    match op {
        Opcode::Ret { .. } | Opcode::Throw { .. } | Opcode::Rethrow { .. } => return vec![],
        Opcode::JAlways { offset } => {
            found.push(i as i64 + *offset as i64 + 1);
        }
        _ => {
            found.push(i as i64 + 1);
            let offsets: Vec<i64> = match op {
                Opcode::JTrue { offset, .. }
                | Opcode::JFalse { offset, .. }
                | Opcode::JNull { offset, .. }
                | Opcode::JNotNull { offset, .. }
                | Opcode::JSLt { offset, .. }
                | Opcode::JSGte { offset, .. }
                | Opcode::JSGt { offset, .. }
                | Opcode::JSLte { offset, .. }
                | Opcode::JULt { offset, .. }
                | Opcode::JUGte { offset, .. }
                | Opcode::JNotLt { offset, .. }
                | Opcode::JNotGte { offset, .. }
                | Opcode::JEq { offset, .. }
                | Opcode::JNotEq { offset, .. }
                | Opcode::Trap { offset, .. } => vec![*offset as i64],
                Opcode::Switch { offsets, end, .. } => {
                    let mut v: Vec<i64> = offsets.iter().map(|o| *o as i64).collect();
                    v.push(*end as i64);
                    v
                }
                _ => Vec::new(),
            };
            for o in offsets {
                found.push(i as i64 + o + 1);
            }
        }
    }
    found
        .into_iter()
        .filter(|&s| s >= 0 && s < n)
        .map(|s| s as usize)
        .collect()
}

fn has_offset(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::JTrue { .. }
            | Opcode::JFalse { .. }
            | Opcode::JNull { .. }
            | Opcode::JNotNull { .. }
            | Opcode::JSLt { .. }
            | Opcode::JSGte { .. }
            | Opcode::JSGt { .. }
            | Opcode::JSLte { .. }
            | Opcode::JULt { .. }
            | Opcode::JUGte { .. }
            | Opcode::JNotLt { .. }
            | Opcode::JNotGte { .. }
            | Opcode::JEq { .. }
            | Opcode::JNotEq { .. }
            | Opcode::Trap { .. }
            | Opcode::Switch { .. }
    )
}

fn is_branch(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::Ret { .. }
            | Opcode::Throw { .. }
            | Opcode::Rethrow { .. }
            | Opcode::Switch { .. }
            | Opcode::JAlways { .. }
    ) || has_offset(op)
}

/// `interfaces._may_carry`.
fn may_carry(ops: &[Opcode], i: usize) -> bool {
    match &ops[i] {
        Opcode::ToVirtual { .. } => {
            i + 1 < ops.len()
                && matches!(ops[i + 1], Opcode::SetField { .. } | Opcode::SetThis { .. })
        }
        Opcode::Mov { .. } | Opcode::Field { .. } | Opcode::GetThis { .. } => true,
        op => op.name().starts_with("Call"),
    }
}

/// A function's registers split into webs (`interfaces._Webs`).
pub struct Webs {
    findex: usize,
    written: Vec<Option<u32>>,
    writes: HashMap<u32, Vec<usize>>,
    split: HashSet<u32>,
    parent: HashMap<u32, u32>,
    use_map: HashMap<(usize, u32), u32>,
    /// web root (find of a definition op index) per write op index.
    web_root: HashMap<usize, u32>,
}

impl Webs {
    fn find(&mut self, x: u32) -> u32 {
        self.parent.entry(x).or_insert(x);
        let mut root = x;
        while self.parent[&root] != root {
            root = self.parent[&root];
        }
        let mut cur = x;
        while self.parent[&cur] != root {
            let next = self.parent[&cur];
            self.parent.insert(cur, root);
            cur = next;
        }
        root
    }

    fn solve(&mut self, ops: &[Opcode]) {
        let split = self.split.clone();
        let n = ops.len();
        // ends: block-end op index -> successors
        let mut ends: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            if is_branch(op) {
                ends.insert(i, successors(ops, i));
            }
        }
        let mut starts: HashSet<usize> = HashSet::new();
        starts.insert(0);
        for succs in ends.values() {
            for &s in succs {
                starts.insert(s);
            }
        }
        for &i in ends.keys() {
            starts.insert(i + 1);
        }
        let mut leaders: Vec<usize> = starts.into_iter().filter(|&s| s < n).collect();
        leaders.sort_unstable();
        let mut blocks: Vec<(usize, usize)> = Vec::new();
        for (k, &s) in leaders.iter().enumerate() {
            let e = leaders.get(k + 1).copied().unwrap_or(n);
            blocks.push((s, e));
        }
        let mut block_of: HashMap<usize, usize> = HashMap::new();
        let mut block_succ: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
        for (bi, &(s, e)) in blocks.iter().enumerate() {
            block_of.insert(s, bi);
            let last = e - 1;
            let succs = if let Some(s2) = ends.get(&last) {
                s2.clone()
            } else if e < n {
                vec![e]
            } else {
                Vec::new()
            };
            block_succ[bi] = succs;
        }
        // gen: last write of each split reg in the block
        let mut gen: Vec<HashMap<u32, HashSet<usize>>> = vec![HashMap::new(); blocks.len()];
        for (bi, &(first, end)) in blocks.iter().enumerate() {
            for i in first..end {
                if let Some(Some(w)) = self.written.get(i) {
                    if split.contains(w) {
                        gen[bi].insert(*w, HashSet::from([i]));
                    }
                }
            }
        }
        // held: reaching defs per block start
        let mut held: HashMap<usize, HashMap<u32, HashSet<usize>>> = HashMap::new();
        let init: HashMap<u32, HashSet<usize>> =
            split.iter().map(|&r| (r, HashSet::new())).collect();
        held.insert(0, init);
        let mut pending = vec![0usize];
        while let Some(start) = pending.pop() {
            let Some(bi) = block_of.get(&start).copied() else { continue };
            let mut out: HashMap<u32, HashSet<usize>> = held[&start].clone();
            for (r, defs) in &gen[bi] {
                out.insert(*r, defs.clone());
            }
            for &succ in &block_succ[bi] {
                let Some(sbi) = block_of.get(&succ).copied() else { continue };
                let sstart = blocks[sbi].0;
                match held.get_mut(&sstart) {
                    None => {
                        held.insert(sstart, out.clone());
                        pending.push(sstart);
                    }
                    Some(target) => {
                        let mut grew = false;
                        for (r, defs) in &out {
                            let e = target.entry(*r).or_default();
                            let before = e.len();
                            e.extend(defs.iter().copied());
                            if e.len() != before {
                                grew = true;
                            }
                        }
                        if grew {
                            pending.push(sstart);
                        }
                    }
                }
            }
        }
        // Walk each block applying reads/writes.
        for &(first, end) in &blocks {
            let mut state: HashMap<u32, HashSet<usize>> = held
                .get(&first)
                .cloned()
                .unwrap_or_else(|| split.iter().map(|&r| (r, HashSet::new())).collect());
            for i in first..end {
                // reads
                for r in reads_op(&ops[i]) {
                    if split.contains(&r) {
                        if let Some(defs) = state.get(&r) {
                            if !defs.is_empty() {
                                let mut sorted: Vec<usize> = defs.iter().copied().collect();
                                sorted.sort_unstable();
                                let first_def = sorted[0];
                                for &other in &sorted[1..] {
                                    let ra = self.find(first_def as u32);
                                    let rb = self.find(other as u32);
                                    if ra != rb {
                                        let (hi, lo) = if ra > rb { (ra, rb) } else { (rb, ra) };
                                        self.parent.insert(hi, lo);
                                    }
                                }
                                self.use_map.insert((i, r), first_def as u32);
                            }
                        }
                    }
                }
                // write
                if let Some(Some(w)) = self.written.get(i) {
                    if split.contains(w) {
                        state.insert(*w, HashSet::from([i]));
                    }
                }
            }
        }
        // Snapshot web roots for every write op index.
        let all_writes: Vec<usize> = self
            .writes
            .values()
            .flatten()
            .copied()
            .collect();
        let mut roots = HashMap::new();
        for d in all_writes {
            let r = self.find(d as u32);
            roots.insert(d, r);
        }
        self.web_root = roots;
    }

    fn define(&mut self, i: usize) -> NodeKey {
        let reg = self.written[i].unwrap();
        if self.split.contains(&reg) {
            let root = self.find(i as u32);
            NodeKey(NODE_W, self.findex as u32, root)
        } else {
            node_r(self.findex, reg)
        }
    }

    fn use_node(&mut self, i: usize, reg: u32) -> NodeKey {
        if !self.split.contains(&reg) {
            return node_r(self.findex, reg);
        }
        match self.use_map.get(&(i, reg)) {
            Some(&first) => {
                let root = self.find(first);
                NodeKey(NODE_W, self.findex as u32, root)
            }
            None => NodeKey(NODE_W, self.findex as u32, u32::MAX - reg),
        }
    }

    fn nodes(&self, reg: u32, defs: Option<&[usize]>) -> HashSet<NodeKey> {
        if !self.split.contains(&reg) {
            return HashSet::from([node_r(self.findex, reg)]);
        }
        let own = self.writes.get(&reg).cloned().unwrap_or_default();
        let chosen: Vec<usize> = match defs {
            Some(d) => d.iter().copied().filter(|x| own.contains(x)).collect(),
            None => Vec::new(),
        };
        let use_defs = if defs.is_some() && !chosen.is_empty() {
            chosen
        } else {
            own
        };
        use_defs
            .iter()
            .map(|&d| {
                let root = self.web_root.get(&d).copied().unwrap_or(d as u32);
                NodeKey(NODE_W, self.findex as u32, root)
            })
            .collect()
    }
}

fn webs_new(
    code: &Bytecode,
    func: &Function,
    virtual_regs: &HashSet<u32>,
    nargs: usize,
) -> Option<Webs> {
    let _ = code;
    let findex = func.findex.0;
    let ops = &func.ops;
    let written: Vec<Option<u32>> = ops.iter().map(|op| writes_op(op)).collect();
    let mut writes: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, w) in written.iter().enumerate() {
        if let Some(r) = w {
            if virtual_regs.contains(r) {
                writes.entry(*r).or_default().push(i);
            }
        }
    }
    // candidates: regs with >1 write where some def may carry a name
    let mut candidates: HashSet<u32> = HashSet::new();
    for (&r, defs) in &writes {
        if defs.len() > 1 && r as usize >= nargs && defs.iter().any(|&d| may_carry(ops, d)) {
            candidates.insert(r);
        }
    }
    if candidates.is_empty() {
        return None;
    }
    // whole registers: debug-named, address-taken, try-body writes
    let mut whole: HashSet<u32> = HashSet::new();
    if let Some(assigns) = &func.assigns {
        for &(_, pos) in assigns {
            // crashlink: `assign[1].value - 1` is the op index
            let index = pos.wrapping_sub(1);
            if let Some(w) = written.get(index).copied().flatten() {
                whole.insert(w);
            }
        }
    }
    for (i, op) in ops.iter().enumerate() {
        match op {
            Opcode::Ref { src, .. } => {
                whole.insert(src.0);
            }
            Opcode::Trap { exc, offset, .. } => {
                whole.insert(exc.0);
                let end = (i + *offset as usize + 1).min(ops.len());
                for w in &written[i + 1..end] {
                    if let Some(r) = w {
                        whole.insert(*r);
                    }
                }
            }
            _ => {}
        }
    }
    let split: HashSet<u32> = candidates.difference(&whole).copied().collect();
    if split.is_empty() {
        return None;
    }
    let mut webs = Webs {
        findex,
        written,
        writes,
        split,
        parent: HashMap::new(),
        use_map: HashMap::new(),
        web_root: HashMap::new(),
    };
    webs.solve(ops);
    Some(webs)
}

/// `interfaces._owner_slot`: the class declaring flattened field `flat` of
/// `obj` and the field's index among its own fields.
fn owner_slot<'a>(
    code: &'a Bytecode,
    obj: &'a TypeObj,
    flat: usize,
) -> Option<(&'a TypeObj, usize)> {
    let mut offset = 0;
    for ancestor in chain(code, obj) {
        if flat < offset + ancestor.own_fields.len() {
            return Some((ancestor, flat - offset));
        }
        offset += ancestor.own_fields.len();
    }
    None
}

/// `interfaces._cache_slots`: the interface each of `owner`'s own unnamed
/// virtual fields holds.
fn cache_slots(
    code: &Bytecode,
    owner: &TypeObj,
    implements: &[usize],
    interfaces: &[InterfaceInfo],
) -> HashMap<usize, usize> {
    let mut found = HashMap::new();
    for (index, field) in owner.own_fields.iter().enumerate() {
        let vti = field.t.0;
        if field.name.0 != 0 {
            continue;
        }
        if !matches!(code.types[vti], Type::Virtual { .. }) {
            continue;
        }
        let matches: Vec<usize> = implements
            .iter()
            .copied()
            .filter(|&ii| interfaces[ii].virtual_ti == vti)
            .collect();
        // widest: the one every other match extends (or is unrelated to)
        let widest: Vec<usize> = matches
            .iter()
            .copied()
            .filter(|&i| {
                matches.iter().all(|&o| {
                    o == i || interfaces[i].ancestors(&interfaces[..]).contains(&o)
                })
            })
            .collect();
        if widest.len() == 1 {
            found.insert(index, widest[0]);
        }
    }
    found
}

/// `interfaces._call_args`: argument registers of a call, receiver included.
fn call_args(op: &Opcode) -> Option<Vec<u32>> {
    match op {
        Opcode::Call0 { .. } => Some(Vec::new()),
        Opcode::Call1 { arg0, .. } => Some(vec![arg0.0]),
        Opcode::Call2 { arg0, arg1, .. } => Some(vec![arg0.0, arg1.0]),
        Opcode::Call3 { arg0, arg1, arg2, .. } => Some(vec![arg0.0, arg1.0, arg2.0]),
        Opcode::Call4 { arg0, arg1, arg2, arg3, .. } => {
            Some(vec![arg0.0, arg1.0, arg2.0, arg3.0])
        }
        Opcode::CallN { args, .. } | Opcode::CallMethod { args, .. } => {
            Some(args.iter().map(|r| r.0).collect())
        }
        Opcode::CallThis { args, .. } => {
            let mut v = vec![0];
            v.extend(args.iter().map(|r| r.0));
            Some(v)
        }
        _ => None,
    }
}

fn call_fun_operand(op: &Opcode) -> Option<RefFun> {
    match op {
        Opcode::Call0 { fun, .. }
        | Opcode::Call1 { fun, .. }
        | Opcode::Call2 { fun, .. }
        | Opcode::Call3 { fun, .. }
        | Opcode::Call4 { fun, .. }
        | Opcode::CallN { fun, .. } => Some(*fun),
        _ => None,
    }
}

/// `code.proto_by_pindex`: resolve a method proto by virtual-table index.
fn proto_by_pindex<'a>(
    code: &'a Bytecode,
    obj: &'a TypeObj,
    pindex: i32,
) -> Option<&'a hlbc::types::ObjProto> {
    let mut cur = Some(obj);
    let mut seen = HashSet::new();
    while let Some(o) = cur {
        if !seen.insert(o as *const TypeObj as usize) {
            break;
        }
        for p in &o.protos {
            if p.pindex == pindex {
                return Some(p);
            }
        }
        cur = o
            .super_
            .filter(|s| s.0 != 0)
            .and_then(|s| code.types[s.0].get_type_obj());
    }
    None
}

struct IfaceComputation {
    named: HashMap<NodeKey, Option<usize>>,
    webs: HashMap<usize, Webs>,
    nargs: HashMap<usize, usize>,
}

fn compute_interfaces_full(
    code: &Bytecode,
    interfaces: &[InterfaceInfo],
    implements: &HashMap<usize, Vec<usize>>,
    abstracts: &[AbstractInfo],
    abstract_by_findex: &HashMap<usize, usize>,
    obj_index: &HashMap<usize, usize>,
) -> IfaceComputation {
    if interfaces.is_empty() {
        return IfaceComputation {
            named: HashMap::new(),
            webs: HashMap::new(),
            nargs: HashMap::new(),
        };
    }

    let virtual_tis: HashSet<usize> = code
        .types
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t, Type::Virtual { .. }))
        .map(|(i, _)| i)
        .collect();
    let is_virtual = |ti: usize| virtual_tis.contains(&ti);

    // slot cache per declaring type index
    let mut slot_cache: HashMap<usize, HashMap<usize, usize>> = HashMap::new();

    // member names: every name a virtual type's field has
    let mut member_names: HashSet<String> = HashSet::new();
    for t in &code.types {
        if let Type::Virtual { fields } = t {
            for f in fields {
                member_names.insert(name_of(code, f.name));
            }
        }
    }

    // open functions: own signature is the only one calls go through
    let mut open_functions: HashSet<usize> = HashSet::new();
    for t in &code.types {
        let Some(obj) = t.get_type_obj() else { continue };
        let mut inherited: HashMap<String, usize> = HashMap::new();
        let ch = chain(code, obj);
        for ancestor in ch.iter().take(ch.len().saturating_sub(1)) {
            for p in &ancestor.protos {
                inherited.insert(name_of(code, p.name), p.findex.0);
            }
        }
        for p in &obj.protos {
            let name = name_of(code, p.name);
            if member_names.contains(&name) {
                open_functions.insert(p.findex.0);
            }
            if let Some(&inf) = inherited.get(&name) {
                if inf != p.findex.0 {
                    open_functions.insert(p.findex.0);
                    open_functions.insert(inf);
                }
            }
        }
        // A static half binds its static methods; an instance half, its dynamic ones.
        let oname = name_of(code, obj.name);
        if !is_static_name(&oname) {
            for (_, &f) in &obj.bindings {
                open_functions.insert(f.0);
            }
        }
    }

    // nargs per findex + abstract value nodes + closure targets
    let mut nargs: HashMap<usize, usize> = HashMap::new();
    let mut abstract_values: Vec<NodeKey> = Vec::new();
    for func in &code.functions {
        let fi = func.findex.0;
        nargs.insert(fi, func.ty(code).args.len());
        if let Some(&ai) = abstract_by_findex.get(&fi) {
            let abs = &abstracts[ai];
            if abs.constructor == Some(func.findex) {
                abstract_values.push(node_ret(fi));
            } else if abs.instance.contains(&func.findex) {
                abstract_values.push(node_r(fi, 0));
            }
        }
        for op in &func.ops {
            match op {
                Opcode::StaticClosure { fun, .. } | Opcode::InstanceClosure { fun, .. } => {
                    open_functions.insert(fun.0);
                }
                Opcode::VirtualClosure { .. } => {
                    // `field` is a Reg holding the pindex; its value isn't
                    // statically known — crashlink resolves it through the
                    // register's type. We skip: rare in practice.
                }
                _ => {}
            }
        }
    }

    let mut sources: HashMap<NodeKey, Vec<Source>> = HashMap::new();
    let add = |node: NodeKey, src: Source, sources: &mut HashMap<NodeKey, Vec<Source>>| {
        sources.entry(node).or_default().push(src);
    };
    for &n in &abstract_values {
        add(n, Source::Unknown, &mut sources);
    }

    // Build webs first (they're needed while scanning ops).
    let mut webs: HashMap<usize, Webs> = HashMap::new();
    for func in &code.functions {
        let fi = func.findex.0;
        let regs: Vec<u32> = func.regs.iter().map(|r| r.0 as u32).collect();
        let virtual_regs: HashSet<u32> = regs
            .iter()
            .enumerate()
            .filter(|(_, &t)| is_virtual(t as usize))
            .map(|(i, _)| i as u32)
            .collect();
        if virtual_regs.is_empty() {
            continue;
        }
        let nargs_fi = *nargs.get(&fi).unwrap_or(&0);
        let Some(web) = webs_new(code, func, &virtual_regs, nargs_fi) else {
            continue;
        };
        // open function params are unconstrained
        if open_functions.contains(&fi) {
            for i in 0..nargs_fi.min(regs.len()) {
                if is_virtual(regs[i] as usize) {
                    add(node_r(fi, i as u32), Source::Unknown, &mut sources);
                }
            }
        }
        webs.insert(fi, web);
    }

    // Scan ops per function.
    for func in &code.functions {
        let fi = func.findex.0;
        let Some(web) = webs.get_mut(&fi) else { continue };
        let regs: Vec<u32> = func.regs.iter().map(|r| r.0 as u32).collect();
        let is_virt = |r: u32| -> bool {
            regs.get(r as usize)
                .is_some_and(|&t| is_virtual(t as usize))
        };
        let ops = &func.ops;
        let open = open_functions.contains(&fi);
        for (index, op) in ops.iter().enumerate() {
            match op {
                Opcode::Ret { ret } => {
                    let reg = ret.0;
                    if is_virt(reg) {
                        let src = if open {
                            Source::Unknown
                        } else {
                            Source::Node(web.use_node(index, reg))
                        };
                        add(node_ret(fi), src, &mut sources);
                    }
                    continue;
                }
                Opcode::SetField { obj, field, src } => {
                    let obj_reg = obj.0;
                    let src_reg = src.0;
                    let obj_ti = regs.get(obj_reg as usize).copied().unwrap_or(0) as usize;
                    if !is_virt(src_reg) {
                        continue;
                    }
                    let Some(owner) = code.types[obj_ti].get_type_obj() else {
                        continue;
                    };
                    if let Some((declaring, slot)) = owner_slot(code, owner, field.0) {
                        let fname = declaring
                            .own_fields
                            .get(slot)
                            .map(|f| name_of(code, f.name))
                            .unwrap_or_default();
                        if !fname.is_empty() {
                            let dti = ti_of(obj_index, declaring).unwrap_or(0);
                            add(
                                node_field(dti, slot),
                                Source::Node(web.use_node(index, src_reg)),
                                &mut sources,
                            );
                        }
                    }
                    continue;
                }
                Opcode::SetThis { field, src } => {
                    let src_reg = src.0;
                    if !is_virt(src_reg) {
                        continue;
                    }
                    // `this` is register 0; its type is the owner.
                    let owner_ti = regs.first().copied().unwrap_or(0) as usize;
                    let Some(owner) = code.types[owner_ti].get_type_obj() else {
                        continue;
                    };
                    if let Some((declaring, slot)) = owner_slot(code, owner, field.0) {
                        let fname = declaring
                            .own_fields
                            .get(slot)
                            .map(|f| name_of(code, f.name))
                            .unwrap_or_default();
                        if !fname.is_empty() {
                            let dti = ti_of(obj_index, declaring).unwrap_or(0);
                            add(
                                node_field(dti, slot),
                                Source::Node(web.use_node(index, src_reg)),
                                &mut sources,
                            );
                        }
                    }
                    continue;
                }
                _ => {}
            }

            let name = op.name();
            if name.starts_with("Call") {
                let args = call_args(op);
                let mut callee: Option<usize> = None;
                if matches!(op, Opcode::CallMethod { .. } | Opcode::CallThis { .. }) {
                    if let Some(arg_regs) = &args {
                        if !arg_regs.is_empty() {
                            let recv_reg = arg_regs[0];
                            let recv_ti =
                                regs.get(recv_reg as usize).copied().unwrap_or(0) as usize;
                            if let Some(recv) = code.types[recv_ti].get_type_obj() {
                                let pindex = match op {
                                    Opcode::CallMethod { field, .. }
                                    | Opcode::CallThis { field, .. } => field.0 as i32,
                                    _ => -1,
                                };
                                if let Some(proto) = proto_by_pindex(code, recv, pindex) {
                                    callee = Some(proto.findex.0);
                                }
                            }
                        }
                    }
                } else if let Some(f) = call_fun_operand(op) {
                    if fun_at(code, f).is_some() {
                        callee = Some(f.0);
                    }
                }
                if let (Some(callee_fi), Some(arg_regs)) = (callee, &args) {
                    for (position, &reg) in arg_regs.iter().enumerate() {
                        let src = if is_virt(reg) {
                            Source::Node(web.use_node(index, reg))
                        } else {
                            Source::Unknown
                        };
                        add(node_r(callee_fi, position as u32), src, &mut sources);
                    }
                }
                if let Some(dst_reg) = writes_op(op) {
                    if is_virt(dst_reg) {
                        let src = match callee {
                            Some(cf) => Source::Node(node_ret(cf)),
                            None => Source::Unknown,
                        };
                        add(web.define(index), src, &mut sources);
                    }
                }
                continue;
            }

            // non-call ops with a virtual dst
            let Some(dst_reg) = writes_op(op) else { continue };
            if !is_virt(dst_reg) {
                continue;
            }
            let node = web.define(index);
            match op {
                Opcode::Null { .. } => {}
                Opcode::Mov { src, .. } => {
                    add(node, Source::Node(web.use_node(index, src.0)), &mut sources);
                }
                Opcode::Field { obj, field, .. } => {
                    let obj_reg = obj.0;
                    let owner_ti = regs.get(obj_reg as usize).copied().unwrap_or(0) as usize;
                    let found = code.types[owner_ti]
                        .get_type_obj()
                        .and_then(|o| owner_slot(code, o, field.0));
                    match found {
                        None => add(node, Source::Unknown, &mut sources),
                        Some((declaring, slot)) => {
                            let fname = declaring
                                .own_fields
                                .get(slot)
                                .map(|f| name_of(code, f.name))
                                .unwrap_or_default();
                            if !fname.is_empty() {
                                let dti = ti_of(obj_index, declaring).unwrap_or(0);
                                add(node, Source::Node(node_field(dti, slot)), &mut sources);
                            } else {
                                // unnamed virtual field: cache interface
                                let src = cache_interface_for(
                                    code, owner_ti, field.0, implements, interfaces,
                                    obj_index, &mut slot_cache,
                                )
                                .map(Source::Iface)
                                .unwrap_or(Source::Unknown);
                                add(node, src, &mut sources);
                            }
                        }
                    }
                }
                Opcode::GetThis { field, .. } => {
                    let owner_ti = regs.first().copied().unwrap_or(0) as usize;
                    let found = code.types[owner_ti]
                        .get_type_obj()
                        .and_then(|o| owner_slot(code, o, field.0));
                    match found {
                        None => add(node, Source::Unknown, &mut sources),
                        Some((declaring, slot)) => {
                            let fname = declaring
                                .own_fields
                                .get(slot)
                                .map(|f| name_of(code, f.name))
                                .unwrap_or_default();
                            if !fname.is_empty() {
                                let dti = ti_of(obj_index, declaring).unwrap_or(0);
                                add(node, Source::Node(node_field(dti, slot)), &mut sources);
                            } else {
                                let src = cache_interface_for(
                                    code, owner_ti, field.0, implements, interfaces,
                                    obj_index, &mut slot_cache,
                                )
                                .map(Source::Iface)
                                .unwrap_or(Source::Unknown);
                                add(node, src, &mut sources);
                            }
                        }
                    }
                }
                Opcode::ToVirtual { src, .. } => {
                    // The conversion that fills a cache slot is to the slot's
                    // interface: `ToVirtual` followed by `SetField`/`SetThis`
                    // storing dst into the same object's field.
                    let mut src_iface = Source::Unknown;
                    if index + 1 < ops.len() {
                        let store = &ops[index + 1];
                        let stored = match store {
                            Opcode::SetField { obj, src: ssrc, .. } => {
                                obj.0 == src.0 && ssrc.0 == dst_reg
                            }
                            Opcode::SetThis { src: ssrc, .. } => {
                                src.0 == 0 && ssrc.0 == dst_reg
                            }
                            _ => false,
                        };
                        if stored {
                            let (store_field, store_obj_reg) = match store {
                                Opcode::SetField { obj, field, .. } => (field.0, obj.0),
                                Opcode::SetThis { field, .. } => (field.0, 0),
                                _ => (0, 0),
                            };
                            let owner_ti =
                                regs.get(store_obj_reg as usize).copied().unwrap_or(0) as usize;
                            if let Some(ii) = cache_interface_for(
                                code, owner_ti, store_field, implements, interfaces,
                                obj_index, &mut slot_cache,
                            ) {
                                src_iface = Source::Iface(ii);
                            }
                        }
                    }
                    add(node, src_iface, &mut sources);
                }
                _ => add(node, Source::Unknown, &mut sources),
            }
        }
    }

    // Solve: a location takes the one name all its sources agree on.
    // Optimistic first, then undecided -> conflict, then re-solve users.
    #[derive(Clone, Copy, PartialEq)]
    enum Val {
        Unknown,
        Conflict,
        Iface(usize),
    }

    fn neutral(node: &NodeKey, nargs: &HashMap<usize, usize>) -> bool {
        match node.0 {
            NODE_W => true,
            NODE_R => {
                let fi = node.1 as usize;
                node.2 as usize >= *nargs.get(&fi).unwrap_or(&0)
            }
            _ => false,
        }
    }

    fn default(node: &NodeKey, nargs: &HashMap<usize, usize>) -> Val {
        if neutral(node, nargs) {
            Val::Unknown
        } else {
            Val::Conflict
        }
    }

    let mut value: HashMap<NodeKey, Val> = sources.keys().map(|&n| (n, Val::Unknown)).collect();
    let mut users: HashMap<NodeKey, Vec<NodeKey>> = HashMap::new();
    for (node, srcs) in &sources {
        for s in srcs {
            if let Source::Node(n) = s {
                users.entry(*n).or_default().push(*node);
            }
        }
    }

    fn solve(
        sources: &HashMap<NodeKey, Vec<Source>>,
        value: &mut HashMap<NodeKey, Val>,
        users: &HashMap<NodeKey, Vec<NodeKey>>,
        nargs: &HashMap<usize, usize>,
        pending: Vec<NodeKey>,
    ) {
        let mut pending = pending;
        while let Some(node) = pending.pop() {
            let mut result = Val::Unknown;
            if let Some(srcs) = sources.get(&node) {
                for s in srcs {
                    let current = match s {
                        Source::Node(n) => {
                            if let Some(&v) = value.get(n) {
                                v
                            } else {
                                default(n, nargs)
                            }
                        }
                        Source::Unknown => Val::Conflict,
                        Source::Iface(i) => Val::Iface(*i),
                    };
                    if current == Val::Unknown {
                        continue;
                    }
                    if result == Val::Unknown {
                        result = current;
                    } else if result != current {
                        result = Val::Conflict;
                    }
                    if result == Val::Conflict {
                        break;
                    }
                }
            }
            if value.get(&node) != Some(&result) {
                value.insert(node, result);
                if let Some(us) = users.get(&node) {
                    pending.extend(us.iter().copied());
                }
            }
        }
    }

    let initial: Vec<NodeKey> = sources.keys().copied().collect();
    solve(&sources, &mut value, &users, &nargs, initial);
    let undecided: Vec<NodeKey> = value
        .iter()
        .filter(|(_, &v)| v == Val::Unknown)
        .map(|(&n, _)| n)
        .collect();
    for &n in &undecided {
        value.insert(n, Val::Conflict);
    }
    let mut second_pending = Vec::new();
    for &n in &undecided {
        if let Some(us) = users.get(&n) {
            second_pending.extend(us.iter().copied());
        }
    }
    solve(&sources, &mut value, &users, &nargs, second_pending);

    let named: HashMap<NodeKey, Option<usize>> = value
        .into_iter()
        .map(|(n, v)| (n, if let Val::Iface(i) = v { Some(i) } else { None }))
        .collect();

    // keep only webs that split
    let webs: HashMap<usize, Webs> = webs
        .into_iter()
        .filter(|(_, w)| !w.split.is_empty())
        .collect();

    IfaceComputation { named, webs, nargs }
}

/// `interfaces.conversion` helper used by `cache_interface_for`.
fn cache_interface_for(
    code: &Bytecode,
    owner_ti: usize,
    flat: usize,
    implements: &HashMap<usize, Vec<usize>>,
    interfaces: &[InterfaceInfo],
    obj_index: &HashMap<usize, usize>,
    slot_cache: &mut HashMap<usize, HashMap<usize, usize>>,
) -> Option<usize> {
    let obj = code.types[owner_ti].get_type_obj()?;
    let (declaring, slot) = owner_slot(code, obj, flat)?;
    let dti = ti_of(obj_index, declaring)?;
    if !slot_cache.contains_key(&dti) {
        // implements of the declaring class's dynamic half
        let impls = implements.get(&dti).cloned().unwrap_or_default();
        slot_cache.insert(dti, cache_slots(code, declaring, &impls, interfaces));
    }
    slot_cache[&dti].get(&slot).copied()
}

// ============================================================================
// metadata.py — `@:` runtime metadata recovery
// ============================================================================

/// A metadata argument value (`metadata.render_value` input).
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    Null,
    Bool(bool),
    Str(String),
    Int(i64),
    Float(f64),
    /// A type constant (`Type` op), kept for the name an enum is registered under.
    TypeRef(usize),
    Array(Vec<MetaValue>),
    /// Dynamic object under construction, fields in insertion order.
    Obj(Vec<(String, MetaValue)>),
}

/// Haxe source of a metadata argument.
pub fn render_value(value: &MetaValue) -> String {
    match value {
        MetaValue::Null => "null".to_string(),
        MetaValue::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        MetaValue::Str(s) => {
            let escaped = s
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('\r', "\\r");
            format!("\"{escaped}\"")
        }
        MetaValue::Int(i) => i.to_string(),
        MetaValue::Float(f) => {
            if f.fract() == 0.0 && f.is_finite() {
                format!("{f:.1}")
            } else {
                format!("{f}")
            }
        }
        MetaValue::TypeRef(_) => "Dynamic".to_string(),
        MetaValue::Array(items) => {
            format!(
                "[{}]",
                items.iter().map(render_value).collect::<Vec<_>>().join(", ")
            )
        }
        MetaValue::Obj(fields) => {
            format!(
                "{{{}}}",
                fields
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", render_value(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    }
}

/// `@a @b(1, 2) ` for a `{name: args}` table (args empty for a bare `@a`).
pub fn render_entries(entries: &BTreeMap<String, Vec<MetaValue>>) -> String {
    let mut parts = String::new();
    for (name, args) in entries {
        if args.is_empty() {
            parts.push_str(&format!("@{name} "));
        } else {
            parts.push_str(&format!(
                "@{name}({}) ",
                args.iter().map(render_value).collect::<Vec<_>>().join(", ")
            ));
        }
    }
    parts
}

/// The metadata of one type, as `{name: [argument values]}` tables
/// (`metadata.Meta`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Meta {
    pub type_: BTreeMap<String, Vec<MetaValue>>,
    pub fields: BTreeMap<String, BTreeMap<String, Vec<MetaValue>>>,
    pub statics: BTreeMap<String, BTreeMap<String, Vec<MetaValue>>>,
}

impl Meta {
    pub fn is_empty(&self) -> bool {
        self.type_.is_empty() && self.fields.is_empty() && self.statics.is_empty()
    }
}

fn meta_table(value: Option<&MetaValue>) -> BTreeMap<String, Vec<MetaValue>> {
    let mut out = BTreeMap::new();
    if let Some(MetaValue::Obj(fields)) = value {
        for (k, v) in fields {
            let args = match v {
                MetaValue::Array(items) => items.clone(),
                _ => Vec::new(),
            };
            out.insert(k.clone(), args);
        }
    }
    out
}

fn meta_of(raw: Option<&MetaValue>) -> Meta {
    let mut meta = Meta::default();
    let Some(MetaValue::Obj(fields)) = raw else {
        return meta;
    };
    for (k, v) in fields {
        match k.as_str() {
            "obj" => meta.type_ = meta_table(Some(v)),
            "fields" | "statics" => {
                let target = if k == "fields" {
                    &mut meta.fields
                } else {
                    &mut meta.statics
                };
                if let MetaValue::Obj(groups) = v {
                    for (name, entries) in groups {
                        target.insert(name.clone(), meta_table(Some(entries)));
                    }
                }
            }
            _ => {}
        }
    }
    meta
}

/// `metadata.recover`: metadata by registered type name.
fn recover_metadata(code: &Bytecode) -> HashMap<String, Meta> {
    let mut found = HashMap::new();
    let entry = match code.get(code.entrypoint) {
        FunPtr::Fun(f) => f,
        FunPtr::Native(_) => return found,
    };

    // constants: string-valued globals -> their string
    let mut constants: HashMap<usize, String> = HashMap::new();
    if let Some(cs) = &code.constants {
        for c in cs {
            if c.fields.is_empty() {
                continue;
            }
            let g = c.global.0;
            if g >= code.globals.len() {
                continue;
            }
            let gt = code.globals[g];
            if let Some(o) = code.types[gt.0].get_type_obj() {
                if name_of(code, o.name) == "String" {
                    if let Some(s) = code.strings.get(c.fields[0]) {
                        constants.insert(g, s.to_string());
                    }
                }
            }
        }
    }

    let mut values: HashMap<u32, MetaValue> = HashMap::new();
    let mut names: HashMap<u32, String> = HashMap::new();

    for op in &entry.ops {
        // branches guard unrelated work; stop at Ret
        if matches!(
            op,
            Opcode::JTrue { .. }
                | Opcode::JFalse { .. }
                | Opcode::JAlways { .. }
                | Opcode::JNull { .. }
                | Opcode::JNotNull { .. }
                | Opcode::Ret { .. }
                | Opcode::Switch { .. }
        ) {
            if matches!(op, Opcode::Ret { .. }) {
                break;
            }
            continue;
        }
        let dst = writes_op(op);
        match op {
            Opcode::String { dst, ptr } => {
                values.insert(dst.0, MetaValue::Str(code[*ptr].to_string()));
            }
            Opcode::Int { dst, ptr } => {
                // `code.ints` stores sign-extended i32; `as i64` widens correctly.
                values.insert(dst.0, MetaValue::Int(code[*ptr] as i64));
            }
            Opcode::Float { dst, ptr } => {
                values.insert(dst.0, MetaValue::Float(code[*ptr]));
            }
            Opcode::Bool { dst, value } => {
                values.insert(dst.0, MetaValue::Bool(*value));
            }
            Opcode::Type { dst, ty } => {
                values.insert(dst.0, MetaValue::TypeRef(ty.0));
            }
            Opcode::Null { dst } => {
                values.insert(dst.0, MetaValue::Null);
            }
            Opcode::GetGlobal { dst, global } => {
                if let Some(s) = constants.get(&global.0) {
                    values.insert(dst.0, MetaValue::Str(s.clone()));
                } else {
                    values.remove(&dst.0);
                }
            }
            Opcode::New { dst } => {
                let reg_ty = entry.regs.get(dst.0 as usize).copied();
                if let Some(rt) = reg_ty {
                    if matches!(code[rt], Type::DynObj) {
                        values.insert(dst.0, MetaValue::Obj(Vec::new()));
                    } else {
                        values.remove(&dst.0);
                    }
                } else {
                    values.remove(&dst.0);
                }
            }
            Opcode::Mov { dst, src }
            | Opcode::ToDyn { dst, src }
            | Opcode::ToSFloat { dst, src }
            | Opcode::ToUFloat { dst, src }
            | Opcode::ToInt { dst, src }
            | Opcode::SafeCast { dst, src }
            | Opcode::UnsafeCast { dst, src }
            | Opcode::Ref { dst, src }
            | Opcode::Unref { dst, src } => {
                if let Some(v) = values.get(&src.0) {
                    values.insert(dst.0, v.clone());
                } else {
                    values.remove(&dst.0);
                }
            }
            Opcode::Call1 { dst, fun, .. }
            | Opcode::Call2 { dst, fun, .. }
            | Opcode::Call3 { dst, fun, .. }
            | Opcode::Call4 { dst, fun, .. }
            | Opcode::CallN { dst, fun, .. } => {
                let args: Vec<u32> = call_args(op).unwrap_or_default();
                let fname = match code.get(*fun) {
                    FunPtr::Fun(_) => qualified_name(code, *fun),
                    FunPtr::Native(n) => format!("{}.{}", code[n.lib], code[n.name]),
                };
                // initEnum: `Call2` with holder type ref
                if matches!(op, Opcode::Call2 { .. }) && fname == "$Type.initEnum" {
                    if let Some(MetaValue::TypeRef(ti)) = values.get(&args[1]) {
                        if matches!(code.types[*ti], Type::Enum { .. }) {
                            if let Type::Enum { name, .. } = &code.types[*ti] {
                                names.insert(dst.0, name_of(code, *name));
                            }
                        }
                    }
                    continue;
                }
                // initClass / initEnum Call3: name arg
                if matches!(op, Opcode::Call3 { .. })
                    && (fname == "$Type.initClass" || fname == "$Type.initEnum")
                {
                    if args.len() >= 3 {
                        if let Some(MetaValue::Str(s)) = values.get(&args[2]) {
                            names.insert(dst.0, s.clone());
                        }
                    }
                    continue;
                }
                if dst.0 == u32::MAX {
                    continue;
                }
                if fname.ends_with("alloc_array") && args.len() == 2 {
                    if let Some(MetaValue::Int(n)) = values.get(&args[1]) {
                        values.insert(
                            dst.0,
                            MetaValue::Array(vec![MetaValue::Null; (*n).max(0) as usize]),
                        );
                        continue;
                    }
                }
                if !args.is_empty() {
                    if let Some(MetaValue::Array(items)) = values.get(&args[0]) {
                        values.insert(dst.0, MetaValue::Array(items.clone()));
                        continue;
                    }
                }
                values.remove(&dst.0);
            }
            Opcode::SetArray { array, index, src } => {
                let idx = values.get(&index.0).and_then(|v| match v {
                    MetaValue::Int(i) => Some(*i),
                    _ => None,
                });
                let item = values.get(&src.0).cloned().unwrap_or(MetaValue::Null);
                if let (Some(MetaValue::Array(items)), Some(i)) =
                    (values.get_mut(&array.0), idx)
                {
                    if i >= 0 && (i as usize) < items.len() {
                        items[i as usize] = item;
                    }
                }
            }
            Opcode::SetField { obj, field, src } => {
                let fname = entry
                    .regs
                    .get(obj.0 as usize)
                    .and_then(|rt| rt.as_obj(code))
                    .and_then(|o| o.fields.get(field.0))
                    .map(|f| name_of(code, f.name))
                    .unwrap_or_default();
                // Only a dynamic object accumulates fields; a named field on
                // anything else is the `__meta__` registration or ignored.
                if matches!(values.get(&obj.0), Some(MetaValue::Obj(_))) {
                    let item = values.get(&src.0).cloned().unwrap_or(MetaValue::Null);
                    if let Some(MetaValue::Obj(fields)) = values.get_mut(&obj.0) {
                        fields.push((fname, item));
                    }
                } else if fname == "__meta__" {
                    if let Some(name) = names.get(&obj.0) {
                        let meta = meta_of(values.get(&src.0));
                        if !meta.is_empty() {
                            found.insert(name.clone(), meta);
                        }
                    }
                }
            }
            Opcode::DynSet { obj, field, src } => {
                let fname = code[*field].to_string();
                let item = values.get(&src.0).cloned().unwrap_or(MetaValue::Null);
                if let Some(MetaValue::Obj(fields)) = values.get_mut(&obj.0) {
                    fields.push((fname, item));
                }
            }
            _ => {
                if let Some(d) = dst {
                    values.remove(&d);
                }
            }
        }
    }
    found
}

// ============================================================================
// Public API
// ============================================================================

/// Recovered class metadata for the renderer.
#[derive(Debug, Clone)]
pub struct ClassInfo {
    /// Bytecode name of the class.
    pub name: String,
    /// `Type::Enum` or an `hl.Enum` subclass.
    pub is_enum: bool,
    /// The class is an abstract (`$Name_Impl_` member holder or its dynamic half).
    pub is_abstract: bool,
    /// The abstract's declared name, when `is_abstract`.
    pub abstract_name: Option<String>,
    /// The class is an interface (registered with a `Type::Virtual` instance).
    pub is_interface: bool,
    /// Names of the interfaces the class implements.
    pub implements: Vec<String>,
    /// Type indices of the interfaces the class implements.
    pub implements_ti: Vec<usize>,
    /// Recovered abstract properties.
    pub properties: Vec<PropertyInfo>,
    /// `@:` runtime metadata, when present.
    pub meta: Option<Meta>,
}

fn is_hl_enum_class(code: &Bytecode, obj: &TypeObj) -> bool {
    for o in chain(code, obj) {
        if name_of(code, o.name) == "hl.Enum" {
            return true;
        }
        if o.own_fields.iter().any(|f| {
            let n = name_of(code, f.name);
            n == "__evalues__" || n == "__constructs__"
        }) {
            return true;
        }
    }
    false
}

/// The main entry point: recovered class metadata for `obj`.
///
/// `obj` may be either half (static `$Name` or dynamic `Name`); lookups are
/// normalized across both halves, matching crashlink's `primary_obj`.
pub fn class_info(code: &Bytecode, obj: &TypeObj) -> ClassInfo {
    let img = image(code);
    let Some(ti) = ti_of(&img.obj_index, obj) else {
        return ClassInfo {
            name: name_of(code, obj.name),
            is_enum: false,
            is_abstract: false,
            abstract_name: None,
            is_interface: false,
            implements: Vec::new(),
            implements_ti: Vec::new(),
            properties: Vec::new(),
            meta: None,
        };
    };

    let dti = dynamic_ti(code, ti).unwrap_or(ti);
    let sti = static_ti(code, ti).unwrap_or(ti);

    // abstract: check both halves
    let abs_idx = img
        .abstract_by_obj
        .get(&(obj as *const TypeObj as usize))
        .copied()
        .or_else(|| {
            code.types[dti]
                .get_type_obj()
                .and_then(|o| img.abstract_by_obj.get(&(o as *const TypeObj as usize)).copied())
        });
    let (is_abstract, abstract_name, properties) = match abs_idx {
        Some(ai) => {
            let a = &img.abstracts[ai];
            (true, Some(a.declared.clone()), a.properties.clone())
        }
        None => (false, None, Vec::new()),
    };

    // interface: the static half's registration
    let interface_idx = img.interface_by_static.get(&sti).copied();
    let is_interface = interface_idx.is_some();

    // implements: instance half's registrations
    let mut implements_ti = img.implements.get(&dti).cloned().unwrap_or_default();
    implements_ti.sort_unstable();
    implements_ti.dedup();
    let implements: Vec<String> = implements_ti
        .iter()
        .map(|&i| img.interfaces[i].name.clone())
        .collect();

    // enum
    let is_enum = matches!(code.types[ti], Type::Enum { .. })
        || code.types[dti].get_type_obj().is_some_and(|o| is_hl_enum_class(code, o));

    // meta by registered name
    let reg_name = interface_idx
        .map(|i| img.interfaces[i].name.clone())
        .or_else(|| {
            code.types[dti]
                .get_type_obj()
                .map(|o| destaticify(&name_of(code, o.name)))
        });
    let meta = reg_name.and_then(|n| img.metadata.get(&n).cloned());

    ClassInfo {
        name: name_of(code, obj.name),
        is_enum,
        is_abstract,
        abstract_name,
        is_interface,
        implements,
        implements_ti,
        properties,
        meta,
    }
}

/// Whether `obj` is an abstract (`abstracts.abstract_of` + `is_some`).
pub fn is_abstract(code: &Bytecode, obj: &TypeObj) -> bool {
    let img = image(code);
    img.abstract_by_obj
        .contains_key(&(obj as *const TypeObj as usize))
}

/// The abstract `obj` is a member holder of, if any (`abstracts.abstract_of`).
pub fn abstract_of(code: &Bytecode, obj: &TypeObj) -> Option<usize> {
    let img = image(code);
    img.abstract_by_obj
        .get(&(obj as *const TypeObj as usize))
        .copied()
}

/// The abstract `func` is a member of (`abstracts.abstract_of_function`).
pub fn abstract_of_function(code: &Bytecode, func: &Function) -> Option<usize> {
    let img = image(code);
    img.abstract_by_findex.get(&func.findex.0).copied()
}

/// The interface whose static half `obj` is (`typeinit.interface_of`).
/// `obj` may be either half; the static half is used.
pub fn interface_of(code: &Bytecode, obj: &TypeObj) -> Option<usize> {
    let img = image(code);
    let Some(ti) = ti_of(&img.obj_index, obj) else {
        return None;
    };
    let sti = static_ti(code, ti).unwrap_or(ti);
    img.interface_by_static.get(&sti).copied()
}

/// The `InterfaceInfo` `interface_of` returns.
pub fn interface_info(code: &Bytecode, obj: &TypeObj) -> Option<InterfaceInfo> {
    interface_of(code, obj).map(|i| image(code).interfaces[i].clone())
}

/// The interfaces the class whose instance half is `obj` implements
/// (`typeinit.implemented`), as interface indices.
pub fn interface_impls(code: &Bytecode, obj: &TypeObj) -> Vec<usize> {
    let img = image(code);
    let Some(ti) = ti_of(&img.obj_index, obj) else {
        return Vec::new();
    };
    let dti = dynamic_ti(code, ti).unwrap_or(ti);
    img.implements.get(&dti).cloned().unwrap_or_default()
}

/// Names of the interfaces `obj` implements.
pub fn interface_impl_names(code: &Bytecode, obj: &TypeObj) -> Vec<String> {
    let img = image(code);
    interface_impls(code, obj)
        .iter()
        .map(|&i| img.interfaces[i].name.clone())
        .collect()
}

/// The interface whose values have type `virtual` (`typeinit.interface_of_virtual`).
/// Interfaces with the same members share one type; the one with most
/// implementors is the widest.
pub fn interface_of_virtual(code: &Bytecode, virtual_ti: usize) -> Option<usize> {
    let img = image(code);
    let members: Vec<String> = match &code.types[virtual_ti] {
        Type::Virtual { fields } => {
            let mut m: Vec<String> = fields.iter().map(|f| name_of(code, f.name)).collect();
            m.sort();
            m.dedup();
            m
        }
        _ => return None,
    };
    let mut found: Option<usize> = None;
    for (i, itf) in img.interfaces.iter().enumerate() {
        if itf.members == members
            && match found {
                None => true,
                Some(f) => itf.implementors.len() > img.interfaces[f].implementors.len(),
            }
        {
            found = Some(i);
        }
    }
    found
}

/// Members of an interface's value type that its implementors declare `dynamic`
/// (`typeinit.dynamic_members`).
pub fn dynamic_members(code: &Bytecode, virtual_ti: usize) -> Vec<String> {
    let img = image(code);
    let mut found: Vec<String> = Vec::new();
    for itf in &img.interfaces {
        if itf.virtual_ti != virtual_ti {
            continue;
        }
        let Type::Virtual { fields } = &code.types[virtual_ti] else {
            continue;
        };
        for member in fields {
            let name = name_of(code, member.name);
            if found.contains(&name) {
                continue;
            }
            let mti = member.t.0;
            let is_fun = matches!(code.types[mti], Type::Fun(_) | Type::Method(_));
            if !is_fun {
                continue;
            }
            'impls: for &imp_ti in &itf.implementors {
                let mut cur = code.types[imp_ti].get_type_obj();
                let mut seen = HashSet::new();
                while let Some(o) = cur {
                    if !seen.insert(o as *const TypeObj as usize) {
                        break;
                    }
                    if o.own_fields.iter().any(|f| {
                        name_of(code, f.name) == name
                            && matches!(code.types[f.t.0], Type::Fun(_) | Type::Method(_))
                    }) {
                        found.push(name.clone());
                        break 'impls;
                    }
                    cur = o
                        .super_
                        .filter(|s| s.0 != 0)
                        .and_then(|s| code.types[s.0].get_type_obj());
                }
            }
        }
    }
    found
}

/// `interfaces.interface`: the interface the value at `node` was declared as.
pub fn interface_at(code: &Bytecode, node: NodeKey) -> Option<usize> {
    let img = image(code);
    img.named.get(&node).copied().flatten()
}

/// `interfaces.local`: the interface a local of register `reg` was declared as.
/// `defs`, the indices of the ops writing the local, narrow it to a part of
/// the register (by default, the whole of it).
pub fn local_interface(
    code: &Bytecode,
    findex: usize,
    reg: u32,
    defs: Option<&[usize]>,
) -> Option<usize> {
    let img = image(code);
    let nodes: HashSet<NodeKey> = match img.webs.get(&findex) {
        Some(w) => w.nodes(reg, defs),
        None => HashSet::from([node_r(findex, reg)]),
    };
    let mut found: Option<usize> = None;
    for node in nodes {
        if !img.named.contains_key(&node) {
            // _neutral
            let is_neutral = match node.0 {
                NODE_W => true,
                NODE_R => {
                    let fi = node.1 as usize;
                    node.2 as usize >= *img.nargs.get(&fi).unwrap_or(&0)
                }
                _ => false,
            };
            if is_neutral {
                continue;
            }
            return None;
        }
        let current = img.named[&node];
        if current.is_none() || (found.is_some() && current != found) {
            return None;
        }
        found = current;
    }
    found
}

/// `metadata.for_type`: metadata of the type registered under `name`.
pub fn metadata_for_name(code: &Bytecode, name: &str) -> Option<Meta> {
    image(code).metadata.get(name).cloned()
}

/// `metadata.for_type` by class: metadata registered under the class's
/// destaticified name.
pub fn metadata_for_class(code: &Bytecode, obj: &TypeObj) -> Option<Meta> {
    let name = destaticify(&name_of(code, obj.name));
    metadata_for_name(code, &name)
}

/// `metadata.recover`: all recovered `@:` metadata by registered name.
pub fn metadata(code: &Bytecode) -> HashMap<String, Meta> {
    image(code).metadata.clone()
}
