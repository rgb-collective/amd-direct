//! RDNA 4 lowering: MIMG (image_*) to the GFX12 VIMAGE/VSAMPLE encodings, target dwords.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("MIMG")
}
