//! Hardware probe (RDNA 2 iGPU) for what the LDS and flat-segment lowerings assume: runs
//! shaders/ds_flat_probe.s and prints what it stored. `full = false` only reads the aperture
//! bases; `full = true` also exercises LDS and a flat store / load through the shared aperture.

use crate::amdgpu::DOMAIN_GTT;
use crate::pm4;

pub fn run(full: bool) -> Result<(), String> {
    static CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ds_flat_probe.bin"));
    const N: usize = 64;
    const LDS_SIZE_SHIFT: u32 = 15; // COMPUTE_PGM_RSRC2.LDS_SIZE, units of 128 dwords
    let dev = crate::open()?;
    let ctx = dev.context()?;
    let mut code = dev.alloc(4096, DOMAIN_GTT)?;
    code.write(0, CODE);
    let mut out = dev.alloc((N * 64) as u64, DOMAIN_GTT)?;
    out.dwords().fill(0xDEAD_BEEF);
    let d = pm4::Dispatch {
        code_va: code.va,
        rsrc1: pm4::rsrc1(36, false),
        rsrc2: pm4::rsrc2(3, [false, false, false], 0) | 4 << LDS_SIZE_SHIFT,
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [1, 1, 1],
        user_data: vec![out.va as u32, (out.va >> 32) as u32, full as u32],
        wave32: false,
    };
    crate::run(&dev, &ctx, &d, &[&code, &out])?;
    let g = out.dwords();
    let row = |l: usize| g[l * 16..l * 16 + 15].to_vec();
    println!("shared base  {:#010x}_{:08x}   private base {:#010x}_{:08x}", g[1], g[0], g[3], g[2]);
    if !full {
        return Ok(());
    }
    for l in [0usize, 1, 2, 31, 63] {
        println!("lane {l:2}: {:08x?}", &row(l)[4..]);
    }
    let all = |k: usize, f: &dyn Fn(u32) -> u32| (0..N).all(|l| g[l * 16 + k] == f(l as u32));
    let line = |what: &str, ok: bool| println!("{} {what}", if ok { "yes:" } else { "NO: " });
    line("a flat store to shared base + a lands in LDS[a]", all(4, &|l| 0x2000 + l));
    line("a flat load from shared base + a reads LDS[a]", all(5, &|l| 0x1000 + l));
    line("ds_write_addtid_b32 stores at offset + M0 + 4 * lane", all(6, &|l| 0x4000 + l));
    line("ds_read_addtid_b32 loads from offset + M0 + 4 * lane", all(7, &|l| 0x4000 + l));
    line("ds_read_u16_d16 keeps the high half of vdst", all(8, &|l| 0xAAAA_1000 + l));
    line("ds_read_u16_d16_hi keeps the low half of vdst", all(9, &|l| (0x1000 + l) << 16 | 0x5555));
    line("LDS outside the allocation reads 0 after a write there", all(10, &|_| 0));
    line("a PS5 shared-aperture address, moved as the RDNA 4 lowering moves it, lands in LDS", all(11, &|l| 0x6000 + l));
    line("the move maps 0x80000000 -> 0x20000000, 0x70000000 -> 0x10000000, 0x12 -> 0x12", all(12, &|_| 0x2000_0000) && all(13, &|_| 0x1000_0000) && all(14, &|_| 0x12));
    Ok(())
}
