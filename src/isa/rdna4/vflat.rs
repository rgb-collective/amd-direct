//! RDNA 4 lowering: FLAT (flat_*, global_*, scratch_*) to the GFX12 VFLAT/VGLOBAL/VSCRATCH encodings, and s_getreg/s_setreg; target dwords.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("FLAT")
}

/// s_getreg_b32 / s_setreg_b32 / s_setreg_imm32_b32 (SOPK 0x12, 0x13, 0x15).
pub fn lower_setreg(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("s_getreg/s_setreg")
}
