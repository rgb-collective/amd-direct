mod amdgpu;
mod demo;
mod font;
mod isa;
mod pm4;
mod probe16;
mod scenarios;
mod sdwa_hw;
mod sources;
mod vkref;

use amdgpu::{DOMAIN_GTT, Device, Wait};
use std::time::Duration;

const RENDER_NODE: &str = "/dev/dri/by-path/pci-0000:6b:00.0-render";
const TIMEOUT: Duration = Duration::from_secs(2);

static FILL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill.bin"));

fn game_running() -> bool {
    std::process::Command::new("pgrep")
        .arg("kyty_emulator")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn open() -> Result<Device, String> {
    // The render node of the AMD iGPU only; never the NVIDIA card.
    let dev = Device::open(RENDER_NODE)?;
    let info = dev.info()?;
    if info.device_id != 0x164E {
        return Err(format!("unexpected device id {:#x}", info.device_id));
    }
    Ok(dev)
}

fn cmd_info() -> Result<(), String> {
    let dev = open()?;
    let i = dev.info()?;
    println!("device      {} (pci id {:#06x}, chip rev {}, external rev {:#x})", dev.name(), i.device_id, i.chip_rev, i.external_rev);
    println!("family      {} (149 = AMDGPU_FAMILY_GC_10_3_6, Raphael, gfx1036)", i.family);
    println!("shader      {} SE x {} SA, {} CUs active, wave size {}, max sclk {} MHz", i.num_se, i.sa_per_se, i.cu_active, i.wave_size, i.max_sclk_khz / 1000);
    println!("drm minor   {}", dev.drm_minor);
    Ok(())
}

fn cmd_m1() -> Result<(), String> {
    let dev = open()?;
    let ctx = dev.context()?;
    const GROUPS: u32 = 16;
    const N: usize = 64 * GROUPS as usize;
    let mut code = dev.alloc(4096, DOMAIN_GTT)?;
    code.write(0, FILL);
    let mut out = dev.alloc((N * 4) as u64, DOMAIN_GTT)?;
    out.dwords().fill(0xDEAD_BEEF);

    let d = pm4::Dispatch {
        code_va: code.va,
        rsrc1: pm4::rsrc1(4, false),
        rsrc2: pm4::rsrc2(2, [true, false, false], 0),
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [GROUPS, 1, 1],
        user_data: vec![out.va as u32, (out.va >> 32) as u32],
        wave32: false,
    };
    let mut s = pm4::Stream::default();
    d.emit(&mut s);
    s.pad();
    let mut ib = dev.alloc((s.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.dwords()[..s.dw.len()].copy_from_slice(&s.dw);

    println!("code va {:#x} ({} bytes), out va {:#x}, ib {} dwords", code.va, FILL.len(), out.va, s.dw.len());
    match ctx.submit_and_wait(&ib, s.dw.len(), &[&code, &out, &ib], TIMEOUT)? {
        Wait::Done(t) => println!("dispatch done in {:?}", t),
        Wait::TimedOut => return Err(format!("timed out after {:?}, reset flags {:#x}", TIMEOUT, ctx.reset_flags())),
    }
    let got = &out.dwords()[..N];
    let bad: Vec<_> = got.iter().enumerate().filter(|(i, v)| **v != *i as u32 * 3 + 7).take(8).collect();
    println!("first values {:?}", &got[..8]);
    if bad.is_empty() {
        println!("PASS: all {N} values are i*3+7");
        Ok(())
    } else {
        Err(format!("FAIL: mismatches (index, value) {:?}", bad))
    }
}

/// Runs shaders/sdwa_mov.s: what does RDNA 2 hardware do with v_mov_b32 SDWA neg/abs?
fn cmd_sdwa_mov() -> Result<(), String> {
    static CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sdwa_mov.bin"));
    let dev = open()?;
    let ctx = dev.context()?;
    const GROUPS: u32 = 4;
    const N: usize = 64 * GROUPS as usize;
    let mut code = dev.alloc(4096, DOMAIN_GTT)?;
    code.write(0, CODE);
    let mut out = dev.alloc((N * 32) as u64, DOMAIN_GTT)?;
    out.dwords().fill(0xDEAD_BEEF);
    let d = pm4::Dispatch {
        code_va: code.va,
        rsrc1: pm4::rsrc1(16, false),
        rsrc2: pm4::rsrc2(2, [true, false, false], 0),
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [GROUPS, 1, 1],
        user_data: vec![out.va as u32, (out.va >> 32) as u32],
        wave32: false,
    };
    run(&dev, &ctx, &d, &[&code, &out])?;
    let g = out.dwords();
    let mut bad = 0;
    for i in 0..N {
        let r = &g[i * 8..i * 8 + 7];
        let f = (i as f32 - 100.5).to_bits();
        let b = (i as u32).wrapping_mul(0x9E37_79B1);
        let want = [f, b, f ^ 0x8000_0000, f & 0x7FFF_FFFF, b ^ 0x8000_0000, b & 0x7FFF_FFFF, b | 0x8000_0000];
        if r != want {
            bad += 1;
            if bad <= 4 {
                println!("  thread {i}: got {r:08x?}\n            want {want:08x?}");
            }
        }
    }
    if bad == 0 {
        println!("PASS: on all {N} threads neg flips bit 31, abs clears it, neg+abs sets it, on float and arbitrary bit patterns");
        Ok(())
    } else {
        Err(format!("{bad} of {N} threads differ from the sign-bit model"))
    }
}

/// Builds the IB for one dispatch, submits it and waits.
fn run(dev: &Device, ctx: &amdgpu::Context, d: &pm4::Dispatch, bos: &[&amdgpu::Buffer]) -> Result<Duration, String> {
    let mut s = pm4::Stream::default();
    d.emit(&mut s);
    s.pad();
    let mut ib = dev.alloc((s.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.dwords()[..s.dw.len()].copy_from_slice(&s.dw);
    let mut all: Vec<&amdgpu::Buffer> = bos.to_vec();
    all.push(&ib);
    match ctx.submit_and_wait(&ib, s.dw.len(), &all, TIMEOUT)? {
        Wait::Done(t) => Ok(t),
        Wait::TimedOut => Err(format!("timed out after {:?}, reset flags {:#x}", TIMEOUT, ctx.reset_flags())),
    }
}

fn load_cs(hash: &str) -> Result<Vec<u8>, String> {
    std::fs::read(format!("out/cs/{hash}.bin")).map_err(|e| format!("out/cs/{hash}.bin: {e} (run extract first)"))
}

const SHADERS: &str = "/home/tremor/KytyPS5/_Build/perf/_PipelineCache/PPSA38500.shaders";

/// Writes Kyty's SPIR-V translations of one program to out/spv/<hash>.<n>.spv.
fn cmd_spirv(hash: &str) -> Result<(), String> {
    let h = u64::from_str_radix(hash, 16).map_err(|e| e.to_string())?;
    let mods = sources::spirv_for(SHADERS, h)?;
    std::fs::create_dir_all("out/spv").map_err(|e| e.to_string())?;
    for (i, m) in mods.iter().enumerate() {
        let bytes: Vec<u8> = m.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(format!("out/spv/{hash}.{i}.spv"), bytes).map_err(|e| e.to_string())?;
    }
    println!("{} SPIR-V modules for {hash}", mods.len());
    Ok(())
}

const SOURCES: &str = "/home/tremor/KytyPS5/_Build/perf/_PipelineCache/PPSA38500.sources";

/// Writes every distinct guest compute program to out/cs/<hash>.bin and an index to out/cs.tsv.
fn cmd_extract(path: &str) -> Result<(), String> {
    let all = sources::read(path)?;
    let mut seen = std::collections::HashSet::new();
    std::fs::create_dir_all("out/cs").map_err(|e| e.to_string())?;
    let mut index = String::from("hash\twave\tcode_dw\tthreads\tgroups\tuser_sgprs\tlds_dw\tscratch_dw\tfloat_mode\ttgid\ttid_comps\ttg_size\n");
    let mut stages = [0usize; 8];
    for s in &all {
        stages[s.stage as usize & 7] += 1;
        if s.stage != sources::STAGE_COMPUTE || !seen.insert(s.code.clone()) {
            continue;
        }
        let bytes: Vec<u8> = s.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(format!("out/cs/{:016x}.bin", s.hash), &bytes).map_err(|e| e.to_string())?;
        let ud: Vec<String> = s.user_data.iter().map(|v| format!("{v:08x}")).collect();
        index += &format!(
            "{:016x}\t{}\t{}\t{:?}\t{:?}\t{}\t{}\t{}\t{:#x}\t{:?}\t{}\t{}\n",
            s.hash, s.wave_size, s.code.len(), s.threads(), s.groups(), ud.join(","), s.lds_dwords(),
            s.scratch_dwords(), s.float_mode(), s.group_id_en(), s.thread_ids_num(), s.tg_size_en()
        );
    }
    std::fs::write("out/cs.tsv", index).map_err(|e| e.to_string())?;
    println!("{} source records; per stage (unknown, vs, ps, cs, mesh, ls, hs, ds) {:?}; {} distinct compute programs", all.len(), stages, seen.len());
    Ok(())
}

fn main() {
    // Vulkan is only used for the Kyty reference runs: load RADV alone, never the NVIDIA ICD.
    unsafe { std::env::set_var("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/radeon_icd.json") };
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("info");
    let allow = cmd.starts_with("isa-") || cmd == "extract" || cmd == "spirv" || args.iter().any(|a| a == "--while-playing");
    if cmd != "info" && game_running() && !allow {
        eprintln!("kyty_emulator is running; not touching the GPU (pass --while-playing to override)");
        std::process::exit(2);
    }
    let r = match cmd {
        "info" => cmd_info(),
        "m1" => cmd_m1(),
        "sdwa-mov" => cmd_sdwa_mov(),
        "sdwa-hw" => sdwa_hw::cmd_hw(&args),
        "half16-probe" => probe16::probe(args.get(2).map(String::as_str).filter(|a| !a.starts_with("--"))),
        "ds-flat-probe" => isa::rdna4::vflat::probe::run(args.iter().any(|a| a == "full")),
        "m2-clear" => scenarios::clear(false),
        "m2-clear-rl1" => scenarios::clear(true),
        "m2-particle" => scenarios::particle(false),
        "m2-particle-rl1" => scenarios::particle(true),
        "spirv" => cmd_spirv(args.get(2).map(String::as_str).unwrap_or("444dcb1ad39517da")),
        "demo" => demo::run(args.get(2).and_then(|a| a.parse().ok()).unwrap_or(600)),
        "isa-split" => isa::check::split(),
        "isa-harvest" => isa::check::harvest(),
        "isa-fields" => isa::check::fields_check(),
        "isa-semantics" => isa::check::semantics_check(),
        "isa-vgprs" => isa::check::vgprs_check(),
        "isa-rdna2" => isa::rdna2::lower_all(),
        "isa-samples" => isa::check::samples(),
        "isa-rdna4" => isa::rdna4::census(),
        "isa-rdna4-all" => isa::rdna4::lower_all(),
        "isa-sdwa" => isa::check::sdwa_census(),
        "isa-sdwa-shapes" => sdwa_hw::cmd_shapes(),
        "isa-check" => isa::check::check(),
        "extract" => cmd_extract(args.get(2).map(String::as_str).unwrap_or(SOURCES)),
        other => Err(format!("unknown command {other}; use info | m1")),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
