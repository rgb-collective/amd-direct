//! RDNA 4 lowering: SDWA forms of VOP1/VOP2/VOPC (RDNA 4 has no SDWA). Returns plain ALU instructions in SOURCE (GFX10) numbering; mod.rs re-encodes them.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<Inst>, Todo> {
    Err("SDWA")
}
