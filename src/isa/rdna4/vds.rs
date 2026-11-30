//! RDNA 4 lowering: DS (ds_*, LDS access), target dwords.
//!
//! GFX12 keeps the GFX10 DS format: encoding 0x36, offset0 in bits 0-7, offset1 in 8-15, the
//! opcode in 18-25, then addr, data0, data1, vdst one byte each. Every DS opcode the corpus uses
//! has the same number on GFX12 (LLVM's DS_Real tables; only the mnemonics changed: read ->
//! load, write -> store, read2/write2 -> *_2addr, st64 -> stride64, min/max_f32 -> min/max_num).
//! What differs:
//! - bit 17 (gds) does not exist: GFX12 has no GDS. The corpus never sets it.
//! - ds_cmpst_* became ds_cmpstore_* with the two data operands exchanged: GFX10 compares with
//!   data0 and stores data1, GFX11+ compares with data1 and stores data0.
//!
//! Facts the unchanged instructions rely on:
//! - M0 is an implicit operand of the addtid forms (address = offset + M0[15:0] + lane * 4) and is
//!   not encoded, so its GFX11+ register number (125) only matters where M0 is written; the ALU
//!   lowering renumbers those writes. The PS5 programs use these forms with M0 = 0 as per-lane
//!   spill slots inside the LDS size they declare.
//! - ds_read_u16_d16 / _hi write one 16-bit half of vdst and keep the other half, on both
//!   generations (LLVM ties vdst as an input and selects them only where unused bits are preserved).
//! - ds_bpermute_b32 reads data0 of another lane and does not touch LDS memory; GFX12 keeps this
//!   opcode next to the new ds_bpermute_fi_b32, which additionally reads inactive lanes.
//! - LDS operations count on lgkmcnt on GFX10 and on dscnt on GFX12.
//! The addtid address, the kept halves and the bounds check (a write outside the allocation is
//! dropped, a read returns 0) can be observed on RDNA 2 with `vflat::probe`.

use super::{Cx, Todo};
use crate::isa::Inst;

/// DS opcodes whose GFX12 encoding is the GFX10 one: the same number, operand roles and fields.
fn same_on_gfx12(op: u16) -> bool {
    matches!(
        op,
        0x00 // ds_add_u32
        | 0x07 | 0x08 // ds_min_u32, ds_max_u32
        | 0x0A // ds_or_b32
        | 0x0D | 0x0E | 0x0F // ds_write_b32, ds_write2_b32, ds_write2st64_b32
        | 0x12 | 0x13 // ds_min_f32, ds_max_f32
        | 0x1F // ds_write_b16
        | 0x20 | 0x21 // ds_add_rtn_u32, ds_sub_rtn_u32
        | 0x36 | 0x37 | 0x38 // ds_read_b32, ds_read2_b32, ds_read2st64_b32
        | 0x4D | 0x4E // ds_write_b64, ds_write2_b64
        | 0x76 | 0x77 // ds_read_b64, ds_read2_b64
        | 0xA6 | 0xA7 // ds_read_u16_d16, ds_read_u16_d16_hi
        | 0xB0 | 0xB1 // ds_write_addtid_b32, ds_read_addtid_b32
        | 0xB3 // ds_bpermute_b32
        | 0xDE | 0xDF // ds_write_b96, ds_write_b128
        | 0xFE | 0xFF // ds_read_b96, ds_read_b128
    )
}

/// ds_cmpst_rtn_b32: compare-and-store whose data operands GFX11+ exchanged.
const DS_CMPST_RTN_B32: u16 = 0x30;

pub fn lower(i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    if i.get("gds") != 0 {
        return Err("DS with gds (GFX12 has no GDS)");
    }
    if i.stray_bits().0 != 0 {
        return Err("DS with reserved bits set");
    }
    let mut o = i.clone();
    if i.op == DS_CMPST_RTN_B32 {
        o.set("data0", i.get("data1"));
        o.set("data1", i.get("data0"));
    } else if !same_on_gfx12(i.op) {
        return Err("DS opcode outside the checked set");
    }
    Ok(vec![o.w[0], o.w[1]])
}
