//! RDNA 4 lowering: DPP16/DPP8 forms of VOP1/VOP2 (target dwords).
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("DPP")
}
