//! RDNA 4 lowering: 16-bit operations in the e32 encodings of VOP1/VOP2/VOPC, where GFX11+ addresses register halves. Returns plain ALU instructions in SOURCE (GFX10) numbering; mod.rs re-encodes them.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<Inst>, Todo> {
    Err("16-bit e32 (register halves)")
}
