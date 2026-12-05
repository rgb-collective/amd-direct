mod demo;
mod font;
mod image_replay;
mod image_synth;
mod image_view;
mod probe16;
mod replay;
mod scenarios;
mod sdwa_hw;
mod skinview;
mod tex_probe;
mod vflat_probe;
mod vkref;

// The instruction model, encoders and the raw amdgpu runtime are the library half of this crate.
use amd_direct::{amdgpu, gfx, isa, pm4, sources};

use amdgpu::{DOMAIN_GTT, Device, Wait};
use std::time::Duration;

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
    // The AMD render node only; never the NVIDIA card.
    Device::open(&amdgpu::default_render_node()?)
}

fn cmd_info() -> Result<(), String> {
    let dev = open()?;
    let i = dev.info()?;
    println!("device      {} (pci id {:#06x}, chip rev {}, external rev {:#x})", dev.name(), i.device_id, i.chip_rev, i.external_rev);
    println!("family      {}", i.family);
    println!("shader      {} SE x {} SA, {} CUs active, wave size {}, max sclk {} MHz", i.num_se, i.sa_per_se, i.cu_active, i.wave_size, i.max_sclk_khz / 1000);
    println!("drm minor   {}", dev.drm_minor);
    for ip in [amdgpu::IpType::Graphics, amdgpu::IpType::Compute] {
        for instance in 0..dev.ip_count(ip)? {
            let info = dev.ip_info(ip, instance)?;
            println!(
                "{ip:?} IP {instance}: {}.{}, discovery {:#x}, ring mask {:#x}, IB alignment {}/{} bytes",
                info.major,
                info.minor,
                info.discovery_version,
                info.available_rings,
                info.ib_start_alignment,
                info.ib_size_alignment
            );
        }
    }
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

/// Milestone 4 groundwork: can a buffer live at a PS5 guest address, and can the GPU work on
/// process memory in place? Runs the M1 fill shader into buffers at fixed GPU virtual addresses
/// (addresses GTA VI uses for its own buffers) and into anonymous process memory wrapped as a
/// buffer, and checks every value.
fn cmd_fixed_va() -> Result<(), String> {
    let dev = open()?;
    let ctx = dev.context()?;
    const GROUPS: u32 = 16;
    const N: usize = 64 * GROUPS as usize;
    // The backend's own buffers go high, out of the way of guest addresses (left to itself the
    // driver hands out addresses from 4 GiB up, where PS5 memory also lives).
    let mut code = dev.alloc_at(4096, DOMAIN_GTT, Some(0x7e00_0000_0000))?;
    code.write(0, FILL);
    let mut fill = |out: &mut amdgpu::Buffer, what: &str| -> Result<bool, String> {
        out.dwords()[..N].fill(0xDEAD_BEEF);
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
        let t = run(&dev, &ctx, &d, &[&code, &*out])?;
        let ok = out.dwords()[..N].iter().enumerate().all(|(i, v)| *v == i as u32 * 3 + 7);
        println!("  {what:44} va {:#014x}: {} ({t:?})", out.va, if ok { "PASS" } else { "FAIL" });
        Ok(ok)
    };
    let mut all = true;
    println!("driver-allocated buffers at fixed GPU virtual addresses:");
    for (va, what) in [
        (0x0000_0040_0000u64, "4 MiB (lowest PS5-style address)"),
        (0x0001_0000_0000, "4 GiB"),
        (0x0002_0000_0000, "8 GiB"),
        (0x0010_0000_0000, "64 GiB"),
        (0x00fb_98d5_0000, "GTA VI's 24 MiB buffer (0xfb98d50000)"),
        (0x0104_ae00_0000, "GTA VI's 174 MiB arena (0x104ae00000)"),
        (0x0107_dc6f_0000, "GTA VI's 90 MiB buffer (page of 0x107dc6f200)"),
        (0x7f00_0000_0000, "127 TiB"),
    ] {
        match dev.alloc_at((N * 4) as u64, DOMAIN_GTT, Some(va)) {
            Ok(mut b) => all &= fill(&mut b, what)?,
            Err(e) => {
                println!("  {what:44} {}", e.replace('\n', "").replace(' ', ""));
                all = false;
            }
        }
    }
    println!("process memory wrapped in place (no copy):");
    let size = 2usize << 20;
    let mem = unsafe { mmap(std::ptr::null_mut(), size, 3, 0x22, -1, 0) }; // PROT_READ|WRITE, MAP_PRIVATE|MAP_ANONYMOUS
    if mem as isize == -1 {
        return Err("mmap failed".into());
    }
    match unsafe { dev.wrap_user(mem.cast(), size as u64, 0x0200_0000_0000) } {
        Ok(mut b) => {
            all &= fill(&mut b, "anonymous memory, GPU va 2 TiB")?;
            // The CPU sees the GPU's writes through its own pointer, with no readback.
            let direct = unsafe { std::slice::from_raw_parts(mem.cast::<u32>(), N) };
            let ok = direct.iter().enumerate().all(|(i, v)| *v == i as u32 * 3 + 7);
            println!("  {:44} {}", "same values through the process pointer", if ok { "PASS" } else { "FAIL" });
            all &= ok;
        }
        Err(e) => {
            println!("  userptr: {e}");
            all = false;
        }
    }
    unsafe { munmap(mem, size) };
    if all { Ok(()) } else { Err("some placements failed".into()) }
}

unsafe extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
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
    let allow = cmd.starts_with("isa-") || matches!(cmd, "extract" | "spirv" | "image-synth" | "skin-view") || args.iter().any(|a| a == "--while-playing");
    if cmd != "info" && game_running() && !allow {
        eprintln!("kyty_emulator is running; not touching the GPU (pass --while-playing to override)");
        std::process::exit(2);
    }
    let r = match cmd {
        "info" => cmd_info(),
        "gfx-smoke" => open().and_then(|dev| {
            gfx::smoke(&dev)?;
            println!("PASS: graphics-ring memory write and readback");
            Ok(())
        }),
        "gfx-draw-smoke" => open().and_then(|dev| {
            let frame = gfx::draw_smoke(&dev)?;
            println!(
                "PASS: {}×{} indexed hardware triangle",
                frame.width, frame.height
            );
            Ok(())
        }),
        "m1" => cmd_m1(),
        "sdwa-mov" => cmd_sdwa_mov(),
        "fixed-va" => cmd_fixed_va(),
        "replay" | "image-view" => {
            let dir = args.get(2).filter(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "out/capture/run1".into());
            let only: Vec<String> = args.iter().skip(3).filter(|a| !a.starts_with("--")).cloned().collect();
            let value = |k: &str| args.iter().find_map(|a| a.strip_prefix(k)).map(str::to_string);
            let o = replay::Options {
                exact: args.iter().any(|a| a == "--exact"),
                ieee: args.iter().any(|a| a == "--ieee"),
                dx10_clamp: !args.iter().any(|a| a == "--no-dx10-clamp"),
                timeout: TIMEOUT,
                plans: value("--plans="),
                // Shadow copies are linear unless the standard 64 KiB swizzle is asked for.
                shadow_mode: if value("--shadow=").is_some_and(|m| m.eq_ignore_ascii_case("64kb_s")) { amd_direct::tile::S_64KB } else { amd_direct::tile::LINEAR },
            };
            match cmd {
                "replay" => open().and_then(|dev| replay::cmd(&dev, &dir, &only, &o)),
                _ => open().and_then(|dev| image_view::cmd(&dev, &dir, &only, &o, &value("--out=").unwrap_or_else(|| "out/view/images".into()))),
            }
        }
        "image-synth" => image_synth::cmd(&args),
        "sdwa-hw" => sdwa_hw::cmd_hw(&args),
        "tex-probe" => tex_probe::cmd(&args),
        "tex-probe-map" => tex_probe::cmd_map(&args),
        "isa-tex-layouts" => tex_probe::cmd_layouts(&args),
        "half16-probe" => probe16::probe(args.get(2).map(String::as_str).filter(|a| !a.starts_with("--"))),
        "ds-flat-probe" => vflat_probe::run(args.iter().any(|a| a == "full")),
        "m2-clear" => scenarios::clear(false),
        "m2-clear-rl1" => scenarios::clear(true),
        "m2-particle" => scenarios::particle(false),
        "m2-particle-rl1" => scenarios::particle(true),
        "spirv" => cmd_spirv(args.get(2).map(String::as_str).unwrap_or("444dcb1ad39517da")),
        "skin-view" => skinview::cmd(&args),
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
        "isa-access" => isa::access::run(),
        "isa-check" => isa::check::check(),
        "extract" => cmd_extract(args.get(2).map(String::as_str).unwrap_or(SOURCES)),
        other => Err(format!(
            "unknown command {other}; use info | m1 | gfx-smoke | gfx-draw-smoke"
        )),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
