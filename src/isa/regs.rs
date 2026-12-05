//! Typed register operands: which VGPRs an instruction reads or writes. Target encoders use this
//! to find a spare VGPR for rewrites (and later to rename registers). Widths come from the format
//! fields plus the opcode name's data size; when a width is uncertain it is over-approximated,
//! which can only cost a register, never alias one. `isa-vgprs` compares the result with the
//! registers LLVM prints.

use super::{Ext, Format, Inst};

fn data_width(name: &str) -> u32 {
    for (suf, w) in [
        ("b128", 4), ("dwordx4", 4), ("xyzw", 4), ("b96", 3), ("dwordx3", 3), ("xyz", 3), ("b64", 2),
        ("dwordx2", 2), ("_x2", 2), ("xy", 2),
    ] {
        if name.contains(suf) {
            return w;
        }
    }
    1
}

fn wide_valu(name: &str) -> u32 {
    if name.contains("64") { 2 } else { 1 }
}

/// VALU opcodes whose `vdst` field holds an SGPR.
fn valu_sdst(inst: &Inst) -> bool {
    let n = inst.name();
    n.starts_with("v_cmp") || n.starts_with("v_readlane") || n.starts_with("v_readfirstlane")
}

/// (first VGPR, count) of every VGPR operand.
pub fn vgprs(inst: &Inst) -> Vec<(u32, u32)> {
    let mut v = Vec::new();
    let name = inst.name();
    let src9 = |v: &mut Vec<(u32, u32)>, s: u32, w: u32| {
        if s >= 256 {
            v.push((s - 256, w));
        }
    };
    let w = wide_valu(name);
    match inst.format {
        Format::Vop1 | Format::Vop2 | Format::Vopc => {
            match inst.ext {
                Ext::Sdwa(x) => {
                    if x >> 23 & 1 == 0 {
                        v.push((x & 0xFF, w));
                    }
                }
                Ext::Dpp16(x) | Ext::Dpp8(x) => v.push((x & 0xFF, w)),
                Ext::None => src9(&mut v, inst.get("src0"), w),
            }
            if inst.format != Format::Vop1 {
                let sgpr1 = matches!(inst.ext, Ext::Sdwa(x) if x >> 31 & 1 == 1);
                if !sgpr1 {
                    v.push((inst.get("vsrc1"), w));
                }
            }
            if inst.format != Format::Vopc && !valu_sdst(inst) {
                v.push((inst.get("vdst"), w));
            }
        }
        Format::Vop3 | Format::Vop3p => {
            // FP16 interpolation packs the attribute, channel and high-half bit
            // into SRC0. The high-half bit would look like a VGPR selector.
            let first = usize::from(matches!(
                (inst.format, inst.op),
                (Format::Vop3, 0x342 | 0x343 | 0x35a)
            ));
            for s in &["src0", "src1", "src2"][first..] {
                src9(&mut v, inst.get(s), w);
            }
            if !valu_sdst(inst) {
                v.push((inst.get("vdst"), w.max(if name == "v_mad_u64_u32" { 2 } else { 1 })));
            }
        }
        Format::Vintrp => {
            v.push((inst.get("vsrc"), 1));
            v.push((inst.get("vdst"), 1));
        }
        Format::Ds => {
            let dw = data_width(name);
            let addtid = name.contains("addtid");
            if !addtid {
                v.push((inst.get("addr"), 1));
            }
            let writes = name.starts_with("ds_write") || !name.starts_with("ds_read");
            if writes {
                v.push((inst.get("data0"), dw));
                if name.contains("2") && name.starts_with("ds_write2") || name.contains("cmpst") {
                    v.push((inst.get("data1"), dw));
                }
            }
            let returns = name.starts_with("ds_read") || name.contains("rtn") || name.starts_with("ds_bpermute");
            if returns {
                let n = if name.starts_with("ds_read2") { 2 * dw } else { dw };
                v.push((inst.get("vdst"), n));
            }
        }
        Format::Mubuf | Format::Mtbuf => {
            let na = inst.get("offen") + inst.get("idxen");
            if na > 0 {
                v.push((inst.get("vaddr"), na));
            }
            let mut dw = data_width(name);
            if name.contains("d16") {
                dw = dw.div_ceil(2);
            }
            if name.contains("cmpswap") {
                dw *= 2;
            }
            v.push((inst.get("vdata"), dw + inst.get("tfe")));
        }
        Format::Flat => {
            let saddr_off = inst.get("saddr") == 0x7D;
            let seg = inst.get("seg");
            let na = match seg {
                0 => 2,                      // flat: 64-bit address
                2 => if saddr_off { 2 } else { 1 }, // global
                _ => if saddr_off { 1 } else { 0 }, // scratch
            };
            if na > 0 {
                v.push((inst.get("addr"), na));
            }
            let dw = data_width(name);
            if name.contains("store") || name.contains("atomic") {
                v.push((inst.get("data"), dw));
            }
            if name.contains("load") || name.contains("atomic") && inst.get("glc") == 1 {
                v.push((inst.get("vdst"), dw));
            }
        }
        Format::Mimg => {
            let dmask = inst.get("dmask");
            let mut dw = if name.starts_with("image_gather4") { 4 } else { dmask.count_ones().max(1) };
            if inst.get("d16") == 1 {
                dw = dw.div_ceil(2);
            }
            if name.contains("bvh") {
                dw = 4;
            }
            v.push((inst.get("vdata"), dw + (inst.get("tfe") | inst.get("lwe"))));
            let coords = [1, 2, 3, 3, 2, 3, 3, 4][inst.get("dim") as usize];
            let mut na = if name == "image_get_resinfo" { 1 } else { coords };
            let tail = name.trim_start_matches("image_").splitn(2, '_').nth(1).unwrap_or("");
            for part in tail.split('_') {
                na += match part {
                    "mip" | "l" | "o" | "c" | "b" | "cl" => 1,
                    _ => 0,
                };
            }
            if name.contains("bvh64") {
                na = 12;
            } else if name.contains("bvh") {
                na = 11;
            }
            if inst.nsa.is_empty() {
                v.push((inst.get("vaddr"), na));
            } else {
                let mut addrs = vec![inst.get("vaddr")];
                for d in &inst.nsa {
                    addrs.extend(d.to_le_bytes().iter().map(|&b| b as u32));
                }
                for a in addrs.into_iter().take(na as usize) {
                    v.push((a, 1));
                }
            }
        }
        Format::Exp => {
            for s in ["vsrc0", "vsrc1", "vsrc2", "vsrc3"] {
                v.push((inst.get(s), 1));
            }
        }
        _ => {}
    }
    v
}

/// One past the highest VGPR a program touches.
pub fn vgpr_count(insts: &[(usize, Inst)]) -> u32 {
    insts.iter().flat_map(|(_, i)| vgprs(i)).map(|(f, n)| f + n).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::decode_one;

    #[test]
    fn fp16_interp_attributes_are_not_registers() {
        let cases: [([u32; 2], &[(u32, u32)]); 4] = [
            // v_interp_p1ll_f16 v3, v4, attr31.z high
            ([0xd742_0003, 0x0002_099f], &[(4, 1), (3, 1)]),
            // v_interp_p1lv_f16 v7, v8, attr31.z, v23 high
            ([0xd743_0007, 0x045e_119f], &[(8, 1), (23, 1), (7, 1)]),
            // v_interp_p2_f16 v5, v6, attr31.z, v42 high
            ([0xd75a_0005, 0x04aa_0d9f], &[(6, 1), (42, 1), (5, 1)]),
            // v_fma_f32 v5, v42, v6, v7
            ([0xd54b_0005, 0x041e_0d2a], &[(42, 1), (6, 1), (7, 1), (5, 1)]),
        ];
        for (code, expected) in cases {
            let inst = decode_one(&code, 0).unwrap();
            assert_eq!(vgprs(&inst), expected);
        }
    }
}
