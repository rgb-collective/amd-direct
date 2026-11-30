//! RDNA 4 lowering: SMEM (s_load_*, s_buffer_load_*), target dwords.
//!
//! Not written yet: everything is `Err`.

use super::{Cx, Todo};
use crate::isa::Inst;

pub fn lower(_i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    Err("SMEM")
}
