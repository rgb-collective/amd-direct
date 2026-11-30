//! RDNA 4 lowering: DS (ds_*, LDS access) to the GFX12 VDS encoding, target dwords.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("DS")
}
