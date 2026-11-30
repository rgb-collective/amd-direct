//! Milestone 2: real GTA VI compute programs on the Raphael iGPU, two ways.
//!   native : the PS5 machine code itself (or a minimal static rewrite of it), with PS5-format
//!            descriptors laid out in memory the way the program reads them, via amdgpu PM4.
//!   kyty   : Kyty's SPIR-V translation of the same program from its shader store, through
//!            Vulkan (RADV) on the same iGPU, with the bindings and push data Kyty would give it.
//! Both get identical input bytes; outputs are compared bit for bit.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::{open, pm4, run, vkref};
use std::time::Duration;

/// A PS5/GFX10 buffer descriptor (V#). dword3: DST_SEL XYZW, FORMAT, OOB_SELECT, RESOURCE_LEVEL.
pub(crate) fn vsharp(va: u64, stride: u32, records: u32, format: u32, oob: u32, resource_level: bool) -> [u32; 4] {
    [
        va as u32,
        ((va >> 32) as u32 & 0xFFFF) | (stride << 16),
        records,
        0xFAC | (format << 12) | ((resource_level as u32) << 24) | (oob << 28),
    ]
}

pub(crate) const FMT_32_FLOAT: u32 = 22;
pub(crate) const OOB_STRUCTURED: u32 = 0;
pub(crate) const OOB_RAW: u32 = 3;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    /// A normal f32 in roughly [-range, range].
    fn f32(&mut self, range: f32) -> u32 {
        ((self.next() as f32 / u32::MAX as f32) * 2.0 - 1.0).mul_add(range, 0.0).to_bits()
    }
    /// A normal f16 with magnitude between 2^-4 and 2^4.
    fn f16(&mut self) -> u32 {
        let r = self.next();
        ((r & 1) << 15) | ((11 + (r >> 1) % 9) << 10) | ((r >> 8) & 0x3FF)
    }
}

fn kyty_spirv(hash: &str) -> Result<Vec<u32>, String> {
    let b = std::fs::read(format!("out/spv/{hash}.0.spv")).map_err(|e| format!("out/spv/{hash}.0.spv: {e} (run `spirv {hash}`)"))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn rsrc_for(code: &[u8]) -> u32 {
    // VGPR count from the highest register named in the code is not recorded by Kyty; 64 is
    // more than any of these programs touch.
    let _ = code;
    pm4::rsrc1(64, false)
}

fn report(name: &str, a: &[u32], b: &[u32]) -> usize {
    let diff: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
    if diff.is_empty() {
        println!("  {name}: identical ({} dwords)", a.len());
    } else {
        let worst = diff
            .iter()
            .map(|&i| (f32::from_bits(a[i]) - f32::from_bits(b[i])).abs() / f32::from_bits(b[i]).abs().max(1e-30))
            .fold(0.0f32, f32::max);
        let ulps = diff.iter().map(|&i| (a[i] as i64 - b[i] as i64).unsigned_abs()).max().unwrap();
        println!(
            "  {name}: {} of {} dwords differ (max {} ulp, max relative {:.2e}); first at {}: {:08x} vs {:08x}",
            diff.len(), a.len(), ulps, worst, diff[0], a[diff[0]], b[diff[0]]
        );
    }
    diff.len()
}

/// GTA VI 444dcb1ad39517da: the 7-instruction clear (see main.rs history). Native PS5 code vs Kyty.
pub fn clear(resource_level: bool) -> Result<(), String> {
    let code_bytes = std::fs::read("out/cs/444dcb1ad39517da.bin").map_err(|e| e.to_string())?;
    let records = 0x2800u32;
    let value = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let init = vec![0xDEAD_BEEFu32; (records as usize + 1) * 4];

    let dev = open()?;
    let ctx = dev.context()?;
    let mut code = dev.alloc(4096, DOMAIN_GTT)?;
    code.write(0, &code_bytes);
    let mut out = dev.alloc((init.len() * 4) as u64, DOMAIN_GTT)?;
    out.dwords()[..init.len()].copy_from_slice(&init);
    // The game's own dword3 is 0x0004bfac; only the address and optionally RESOURCE_LEVEL change.
    let mut v = [out.va as u32, ((out.va >> 32) as u32 & 0xFFFF) | (16 << 16), records, 0x0004bfac];
    if resource_level {
        v[3] |= 1 << 24;
    }
    let mut ud = v.to_vec();
    ud.extend_from_slice(&value);
    let d = pm4::Dispatch {
        code_va: code.va,
        rsrc1: rsrc_for(&code_bytes),
        rsrc2: pm4::rsrc2(8, [true, false, false], 0),
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [160, 1, 1],
        user_data: ud,
        wave32: false,
    };
    let t = run(&dev, &ctx, &d, &[&code, &out])?;
    let native = out.dwords()[..init.len()].to_vec();
    drop((out, code, ctx));
    drop(dev);

    // Kyty: binding 0 is the buffer, push 0..3 the clear value, 4..6 the thread bounds, 7 the
    // binding's byte offset, 8 its size.
    let spirv = kyty_spirv("444dcb1ad39517da")?;
    let push = [value[0], value[1], value[2], value[3], records, 1, 1, 0, records * 16];
    let k = vkref::run(&spirv, &[&init], &push, [160, 1, 1])?;
    println!("clear 444dcb1ad39517da, V# dword3 {:08x}: native {:?} (wall, incl. submit), kyty/RADV {:?} (GPU)", v[3], t, k.gpu_time);
    let n = report("native vs kyty", &native, &k.data[0]);
    let want: Vec<u32> = (0..init.len()).map(|i| if i < records as usize * 4 { value[i % 4] } else { 0xDEAD_BEEF }).collect();
    let m = report("native vs expected", &native, &want);
    if n + m == 0 { Ok(()) } else { Err("FAIL".into()) }
}

/// Inputs for GTA VI 5e68c136049fb8d7, a particle update: per element i < count it reads xyz and
/// a packed dword from P (stride 36) and two u16 pairs from Q, mixes in f16 constants from a
/// constant buffer, and writes xyz back with 7 multiply-adds (madmk x4, mac x3).
pub(crate) struct Particle {
    pub(crate) cb0: Vec<u32>,
    pub(crate) cb2: Vec<u32>,
    pub(crate) p: Vec<u32>,
    pub(crate) q: Vec<u32>,
}

pub(crate) const S7: u32 = 0x77;
pub(crate) const STRIDE: u32 = 36;
pub(crate) const FIRST: u32 = 100;
pub(crate) const COUNT: u32 = 3300; // of 55 * 64 = 3520 threads
pub(crate) const QOFF: u32 = 64;
pub(crate) const CB1_INDEX: u32 = 3;

pub(crate) fn particle_inputs() -> Particle {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let base = (S7 * 0x150) as usize / 4;
    let mut cb0 = vec![0u32; base + 0x150 / 4];
    cb0[base + 0x120 / 4] = CB1_INDEX;
    cb0[base + 0xF0 / 4] = FIRST;
    cb0[base + 0x140 / 4] = QOFF;
    cb0[base + 0x4C / 4] = r.next();
    cb0[base + 0x60 / 4] = r.f16() | (r.f16() << 16);
    cb0[base + 0x64 / 4] = r.f16() | (r.f16() << 16);
    cb0[base + 0x68 / 4] = r.f16() | (r.f16() << 16);
    let mut cb2 = vec![0u32; 64];
    cb2[0x54 / 4] = (COUNT << 8) | 0x5A;
    let records = FIRST + 3520 + 16;
    let mut p = vec![0u32; (records * STRIDE / 4) as usize];
    for rec in 0..records as usize {
        for k in 0..3 {
            p[rec * 9 + k] = r.f32(100.0);
        }
        for k in 3..9 {
            p[rec * 9 + k] = r.next();
        }
    }
    let q = (0..(QOFF / 4 + 3520 * 4 + 16)).map(|_| r.next()).collect();
    Particle { cb0, cb2, p, q }
}

pub(crate) fn upload<'d>(dev: &'d Device, data: &[u32]) -> Result<Buffer<'d>, String> {
    let mut b = dev.alloc((data.len() * 4) as u64, DOMAIN_GTT)?;
    b.dwords()[..data.len()].copy_from_slice(data);
    Ok(b)
}

fn particle_native(code_bytes: &[u8], inp: &Particle, resource_level: bool) -> Result<(Vec<u32>, Duration), String> {
    let dev = open()?;
    let ctx = dev.context()?;
    let mut code = dev.alloc(4096, DOMAIN_GTT)?;
    code.write(0, code_bytes);
    let cb0 = upload(&dev, &inp.cb0)?;
    let cb2 = upload(&dev, &inp.cb2)?;
    let mut p = upload(&dev, &inp.p)?;
    let q = upload(&dev, &inp.q)?;
    let rl = resource_level;
    // CB1 holds the V# of CB2 at CB1_INDEX * 16, which the program loads with s_buffer_load_dwordx4.
    let mut cb1 = dev.alloc(4096, DOMAIN_GTT)?;
    let v = vsharp(cb2.va, 0, (inp.cb2.len() * 4) as u32, FMT_32_FLOAT, OOB_RAW, rl);
    cb1.dwords()[(CB1_INDEX * 4) as usize..][..4].copy_from_slice(&v);
    // Table A (s[0:1]): CB1's V# at 0x20. Table B (s[2:3]): CB0 at 0x150, Q at 0xf0, P at 0x270.
    let mut ta = dev.alloc(4096, DOMAIN_GTT)?;
    ta.dwords()[0x20 / 4..][..4].copy_from_slice(&vsharp(cb1.va, 0, 4096, FMT_32_FLOAT, OOB_RAW, rl));
    let mut tb = dev.alloc(4096, DOMAIN_GTT)?;
    tb.dwords()[0x150 / 4..][..4].copy_from_slice(&vsharp(cb0.va, 0, (inp.cb0.len() * 4) as u32, FMT_32_FLOAT, OOB_RAW, rl));
    tb.dwords()[0xF0 / 4..][..4].copy_from_slice(&vsharp(q.va, 0, (inp.q.len() * 4) as u32, FMT_32_FLOAT, OOB_RAW, rl));
    tb.dwords()[0x270 / 4..][..4].copy_from_slice(&vsharp(p.va, STRIDE, (inp.p.len() * 4) as u32 / STRIDE, FMT_32_FLOAT, OOB_STRUCTURED, rl));
    // User data as the game recorded it, except the two table pointers: s[4:7] = 0, 1.0, 0, 0x77.
    let ud = vec![ta.va as u32, (ta.va >> 32) as u32, tb.va as u32, (tb.va >> 32) as u32, 0, 0x3F80_0000, 0, S7];
    let d = pm4::Dispatch {
        code_va: code.va,
        rsrc1: rsrc_for(code_bytes),
        rsrc2: pm4::rsrc2(8, [true, false, false], 0),
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [55, 1, 1],
        user_data: ud,
        wave32: false,
    };
    let t = run(&dev, &ctx, &d, &[&code, &cb0, &cb1, &cb2, &p, &q, &ta, &tb])?;
    let out = p.dwords()[..inp.p.len()].to_vec();
    Ok((out, t))
}

pub fn particle(resource_level: bool) -> Result<(), String> {
    let inp = particle_inputs();
    let spirv = kyty_spirv("5e68c136049fb8d7")?;
    // Kyty: bindings CB0, CB2, P, Q; push 0 = s7, push 1 = packed byte offsets, 2..5 = sizes.
    let sizes = [inp.cb0.len(), inp.cb2.len(), inp.p.len(), inp.q.len()].map(|n| (n * 4) as u32);
    let push = [S7, 0, sizes[0], sizes[1], sizes[2], sizes[3]];
    let k = vkref::run(&spirv, &[&inp.cb0, &inp.cb2, &inp.p, &inp.q], &push, [55, 1, 1])?;
    let kp = &k.data[2];
    let touched = (0..inp.p.len()).filter(|&i| kp[i] != inp.p[i]).count();
    println!("particle 5e68c136049fb8d7: kyty/RADV changed {touched} dwords of P in {:?} (GPU)", k.gpu_time);
    // The Rust RDNA 2 encoder's output, then LLVM-assembled rewrites from tools/rewrite_mad.py.
    let ps5: Vec<u32> = std::fs::read("out/cs/5e68c136049fb8d7.bin")
        .map_err(|e| e.to_string())?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let low = crate::isa::rdna2::lower(&ps5)?;
    crate::isa::rdna2::verify(&ps5, &low)?;
    let code: Vec<u8> = low.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (native, t) = particle_native(&code, &inp, resource_level)?;
    println!(" native, lowered by the Rust RDNA 2 encoder ({} multiply-adds split, {} VGPRs), {t:?} (wall, incl. submit):", low.mads, low.vgprs);
    let mut bad = report("native vs kyty", &native, kp);
    // AMD_DIRECT_DUMP=<dir>: save the buffers (for making pictures).
    let dump = |name: &str, d: &[u32]| {
        if let Ok(dir) = std::env::var("AMD_DIRECT_DUMP") {
            let b: Vec<u8> = d.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/{name}.bin"), b);
        }
    };
    dump("particle_in", &inp.p);
    dump("particle_native", &native);
    dump("particle_kyty", kp);
    for variant in ["muladd", "fma"] {
        let Ok(code) = std::fs::read(format!("out/rw/5e68c136049fb8d7.{variant}.bin")) else { continue };
        let (native, t) = particle_native(&code, &inp, resource_level)?;
        println!(" native, PS5 code with v_mad*/v_mac* rewritten as {variant}, {t:?} (wall, incl. submit):");
        let n = report("native vs kyty", &native, kp);
        dump(&format!("particle_{variant}"), &native);
        if variant == "muladd" {
            bad += n;
        }
    }
    if bad == 0 { Ok(()) } else { Err("FAIL: bit-exact rewrite differs from Kyty".into()) }
}
