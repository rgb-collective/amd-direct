//! RDNA 4 lowering: MUBUF and MTBUF (buffer_*, tbuffer_*) to the GFX12 VBUFFER encoding, target dwords.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("MUBUF/MTBUF")
}
