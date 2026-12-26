//! The name index belongs to one image: a later image at the same address must not inherit it.
use hlbc::index::findex_fun;
use hlbc::types::{FunPtr, Native, RefFun, RefString, RefType};
use hlbc::Bytecode;

fn image(findex: usize) -> Bytecode {
    let mut code = Bytecode::default();
    code.natives.push(Native { name: RefString(0), lib: RefString(0), t: RefType(0), findex: RefFun(findex) });
    code
}

#[inline(never)]
fn resolves(findex: usize) -> bool {
    let code = image(findex);
    matches!(findex_fun(&code, findex), Some(FunPtr::Native(_)))
}

#[test]
fn a_new_image_at_a_reused_address_gets_its_own_index() {
    // Both images are locals of the same frame, so they share an address.
    assert!(resolves(0));
    assert!(resolves(1));
}
