//! Visible demo: every frame, two real GTA VI compute programs run on the Raphael iGPU through
//! raw amdgpu PM4 submissions (no Vulkan, no GL):
//!   444dcb1ad39517da, the game's buffer clear, UNMODIFIED, clears the window's framebuffer.
//!     Only its V# changes: base = our framebuffer, stride 4, format 8_8_8_8_UINT.
//!   5e68c136049fb8d7, the game's particle update, with its 7 multiply-adds split (exact),
//!     moves 3,300 particles in place; the CPU plots them.
//! The CPU copies the finished frame into an SDL2 software window surface. The compositor (on
//! the RTX) only shows the window, as for any desktop window; no compute runs there.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, Wait};
use crate::scenarios::*;
use crate::{font, open, pm4};
use std::ffi::{CString, c_char, c_int, c_void};
use std::time::{Duration, Instant};

#[repr(C)]
pub(crate) struct SdlSurface {
    pub(crate) flags: u32,
    pub(crate) format: *const u32,
    pub(crate) w: c_int,
    pub(crate) h: c_int,
    pub(crate) pitch: c_int,
    pub(crate) pixels: *mut c_void,
}

#[link(name = "SDL2-2.0")]
unsafe extern "C" {
    pub(crate) fn SDL_Init(flags: u32) -> c_int;
    pub(crate) fn SDL_Quit();
    pub(crate) fn SDL_CreateWindow(title: *const c_char, x: c_int, y: c_int, w: c_int, h: c_int, flags: u32) -> *mut c_void;
    pub(crate) fn SDL_DestroyWindow(w: *mut c_void);
    pub(crate) fn SDL_GetWindowSurface(w: *mut c_void) -> *mut SdlSurface;
    pub(crate) fn SDL_UpdateWindowSurface(w: *mut c_void) -> c_int;
    pub(crate) fn SDL_PollEvent(e: *mut [u8; 64]) -> c_int;
    pub(crate) fn SDL_GetError() -> *const c_char;
}

const W: usize = 640;
const H: usize = 480;
const FMT_8888_UINT: u32 = 60;
pub(crate) const CENTERED: c_int = 0x2FFF0000;

struct Program<'d> {
    ib: Buffer<'d>,
    dwords: usize,
}

fn build<'d>(dev: &'d Device, d: &pm4::Dispatch) -> Result<Program<'d>, String> {
    let mut s = pm4::Stream::default();
    d.emit(&mut s);
    s.pad();
    let mut ib = dev.alloc((s.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.dwords()[..s.dw.len()].copy_from_slice(&s.dw);
    Ok(Program { ib, dwords: s.dw.len() })
}

fn hsv(h: f32) -> [u32; 3] {
    let f = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        (40.0 + 60.0 * (1.0 - (k.min(4.0 - k).clamp(0.0, 1.0)))) as u32
    };
    [f(5.0), f(3.0), f(1.0)]
}

pub fn run(max_seconds: u64) -> Result<(), String> {
    // Prove the two programs first, against Kyty's own translation on the same iGPU.
    println!("checking both programs against Kyty's Vulkan translation first...");
    let verified = crate::scenarios::clear(false).is_ok() && crate::scenarios::particle(false).is_ok();
    let clear_code = std::fs::read("out/cs/444dcb1ad39517da.bin").map_err(|e| e.to_string())?;
    // The particle program as the Rust RDNA 2 encoder lowers it from the PS5 original.
    let ps5: Vec<u32> = std::fs::read("out/cs/5e68c136049fb8d7.bin")
        .map_err(|e| e.to_string())?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let part_code: Vec<u8> = crate::isa::rdna2::lower(&ps5)?.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    // AMD_DIRECT_FRAMES=<dir>: also save every third frame there (for making pictures).
    let frames_dir = std::env::var("AMD_DIRECT_FRAMES").ok();

    let dev = open()?;
    let info = dev.info()?;
    let ctx = dev.context()?;

    let mut c1 = dev.alloc(4096, DOMAIN_GTT)?;
    c1.write(0, &clear_code);
    let mut c2 = dev.alloc(4096, DOMAIN_GTT)?;
    c2.write(0, &part_code);
    let mut fb = dev.alloc((W * H * 4) as u64, DOMAIN_GTT)?;

    // Particle program memory, laid out as the game reads it (see scenarios.rs).
    let inp = particle_inputs();
    let cb0 = upload(&dev, &inp.cb0)?;
    let cb2 = upload(&dev, &inp.cb2)?;
    let mut p = upload(&dev, &inp.p)?;
    let q = upload(&dev, &inp.q)?;
    let mut cb1 = dev.alloc(4096, DOMAIN_GTT)?;
    let v = vsharp(cb2.va, 0, (inp.cb2.len() * 4) as u32, FMT_32_FLOAT, OOB_RAW, false);
    cb1.dwords()[(CB1_INDEX * 4) as usize..][..4].copy_from_slice(&v);
    let mut ta = dev.alloc(4096, DOMAIN_GTT)?;
    ta.dwords()[0x20 / 4..][..4].copy_from_slice(&vsharp(cb1.va, 0, 4096, FMT_32_FLOAT, OOB_RAW, false));
    let mut tb = dev.alloc(4096, DOMAIN_GTT)?;
    tb.dwords()[0x150 / 4..][..4].copy_from_slice(&vsharp(cb0.va, 0, (inp.cb0.len() * 4) as u32, FMT_32_FLOAT, OOB_RAW, false));
    tb.dwords()[0xF0 / 4..][..4].copy_from_slice(&vsharp(q.va, 0, (inp.q.len() * 4) as u32, FMT_32_FLOAT, OOB_RAW, false));
    tb.dwords()[0x270 / 4..][..4].copy_from_slice(&vsharp(p.va, STRIDE, (inp.p.len() * 4) as u32 / STRIDE, FMT_32_FLOAT, OOB_STRUCTURED, false));

    let part = build(
        &dev,
        &pm4::Dispatch {
            code_va: c2.va,
            rsrc1: pm4::rsrc1(64, false),
            rsrc2: pm4::rsrc2(8, [true, false, false], 0),
            rsrc3: 0,
            threads: [64, 1, 1],
            groups: [55, 1, 1],
            user_data: vec![ta.va as u32, (ta.va >> 32) as u32, tb.va as u32, (tb.va >> 32) as u32, 0, 0x3F80_0000, 0, S7],
            wave32: false,
        },
    )?;

    let sdl_title = CString::new("amd-direct: GTA VI compute shaders on the AMD iGPU (Esc to close)").unwrap();
    let win = unsafe {
        // Software window surface: SDL draws nothing with the GPU itself.
        std::env::set_var("SDL_FRAMEBUFFER_ACCELERATION", "0");
        if SDL_Init(0x20) != 0 {
            return Err(format!("SDL_Init: {:?}", std::ffi::CStr::from_ptr(SDL_GetError())));
        }
        SDL_CreateWindow(sdl_title.as_ptr(), CENTERED, CENTERED, W as c_int, H as c_int, 0x4)
    };
    if win.is_null() {
        return Err("SDL_CreateWindow failed".into());
    }

    let start = Instant::now();
    let mut frame = 0u64;
    let mut hist_part = vec![0f32; 200];
    let mut hist_clear = vec![0f32; 200];
    let (mut sum_c, mut sum_p) = (0f64, 0f64);
    let mut last_fps = (Instant::now(), 0u64, 0f32);
    let mut event = [0u8; 64];
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    'main: loop {
        while unsafe { SDL_PollEvent(&mut event) } != 0 {
            let ty = u32::from_le_bytes(event[0..4].try_into().unwrap());
            let sym = i32::from_le_bytes(event[20..24].try_into().unwrap());
            if ty == 0x100 || (ty == 0x300 && (sym == 27 || sym == 'q' as i32)) {
                break 'main;
            }
        }
        if start.elapsed() > Duration::from_secs(max_seconds) {
            break;
        }

        // 1. The game's clear program fills the framebuffer, on the iGPU.
        let [r, g, b] = hsv((frame as f32 * 0.002) % 1.0);
        let mut ud = vec![fb.va as u32, ((fb.va >> 32) as u32 & 0xFFFF) | (4 << 16), (W * H) as u32, (0x0004bfac & !(0x7F << 12)) | (FMT_8888_UINT << 12)];
        ud.extend_from_slice(&[b / 3, g / 3, r / 3, 255]);
        let clear = build(
            &dev,
            &pm4::Dispatch {
                code_va: c1.va,
                rsrc1: pm4::rsrc1(64, false),
                rsrc2: pm4::rsrc2(8, [true, false, false], 0),
                rsrc3: 0,
                threads: [64, 1, 1],
                groups: [(W * H / 64) as u32, 1, 1],
                user_data: ud,
                wave32: false,
            },
        )?;
        let t0 = Instant::now();
        let w1 = ctx.submit_and_wait(&clear.ib, clear.dwords, &[&c1, &fb, &clear.ib], Duration::from_secs(2))?;
        let tc = t0.elapsed();
        // 2. The game's particle program moves the particles in place, on the iGPU.
        let t1 = Instant::now();
        let w2 = ctx.submit_and_wait(&part.ib, part.dwords, &[&c2, &cb0, &cb1, &cb2, &p, &q, &ta, &tb, &part.ib], Duration::from_secs(2))?;
        let tp = t1.elapsed();
        if matches!(w1, Wait::TimedOut) || matches!(w2, Wait::TimedOut) {
            return Err(format!("iGPU dispatch timed out, reset flags {:#x}", ctx.reset_flags()));
        }

        // 3. CPU: plot the particles, wrap the ones that left the box, draw stats.
        let mut img: Vec<u32> = fb.dwords()[..W * H].to_vec();
        let pd = p.dwords();
        for rec in FIRST as usize..(FIRST + COUNT) as usize {
            let base = rec * 9;
            // Respawn about 1% of the particles each frame so the game's update keeps pulling.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if seed % 100 == 0 {
                for k in 0..3 {
                    let r = ((seed >> (16 + 12 * k)) & 0xFFF) as f32 / 4095.0;
                    pd[base + k] = (r * 200.0 - 100.0).to_bits();
                }
            }
            for k in 0..3 {
                let v = f32::from_bits(pd[base + k]);
                if !(-100.0..=100.0).contains(&v) {
                    let w = if v.is_finite() { (v + 100.0).rem_euclid(200.0) - 100.0 } else { 0.0 };
                    pd[base + k] = w.to_bits();
                }
            }
            let (x, y, z) = (f32::from_bits(pd[base]), f32::from_bits(pd[base + 1]), f32::from_bits(pd[base + 2]));
            let px = ((x + 100.0) / 200.0 * (W as f32 - 2.0)) as usize;
            let py = ((y + 100.0) / 200.0 * (H as f32 - 60.0)) as usize + 50;
            let shade = (155.0 + z.abs().min(100.0)) as u32;
            let col = 0xFF00_0000 | (shade << 16) | ((shade * 3 / 4) << 8) | 0x40;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                if py + dy < H && px + dx < W {
                    img[(py + dy) * W + px + dx] = col;
                }
            }
        }
        hist_clear.rotate_left(1);
        hist_part.rotate_left(1);
        *hist_clear.last_mut().unwrap() = tc.as_secs_f32() * 1e6;
        *hist_part.last_mut().unwrap() = tp.as_secs_f32() * 1e6;
        sum_c += tc.as_secs_f64();
        sum_p += tp.as_secs_f64();
        frame += 1;
        if last_fps.0.elapsed() >= Duration::from_secs(1) {
            last_fps = (Instant::now(), frame, (frame - last_fps.1) as f32 / last_fps.0.elapsed().as_secs_f32());
        }
        let white = 0xFFFF_FFFF;
        let dim = 0xFFB0_B0B0;
        font::draw(&mut img, W, 8, 6, 2, white, &format!("AMD IGPU, {} CUS: RAW AMDGPU PM4, NO VULKAN", info.cu_active));
        font::draw(&mut img, W, 8, 24, 1, dim, &format!(
            "CLEAR 444DCB1A (UNMODIFIED PS5 CODE) {:6.0} US   PARTICLES 5E68C136 (RUST RDNA2 ENCODER) {:6.0} US",
            sum_c / frame as f64 * 1e6, sum_p / frame as f64 * 1e6));
        font::draw(&mut img, W, 8, 34, 1, dim, &format!(
            "FRAME {}  {:.0} FPS  {} PARTICLES   BIT-EXACT VS KYTY VULKAN: {}", frame, last_fps.2, COUNT, if verified { "YES" } else { "NO" }));
        // Dispatch-time graph along the bottom: clear in blue, particles in orange.
        let gh = 60.0;
        let maxv = hist_clear.iter().chain(&hist_part).cloned().fold(100.0f32, f32::max);
        for (i, (c, pp)) in hist_clear.iter().zip(&hist_part).enumerate() {
            for (v, col, off) in [(c, 0xFF40_A0FF, 0), (pp, 0xFFFF_A040, 1)] {
                let hgt = (v / maxv * gh) as usize;
                for yy in 0..hgt {
                    let (x, y) = (W - 420 + i * 2 + off, H - 4 - yy);
                    img[y * W + x] = col;
                }
            }
        }
        font::draw(&mut img, W, W - 420, H - 76, 1, dim, &format!("SUBMIT-TO-FENCE TIME, LAST 200 FRAMES (MAX {:.0} US)", maxv));

        if let Some(dir) = frames_dir.as_ref().filter(|_| frame % 3 == 0 && frame < 400) {
            let mut ppm = format!("P6 {W} {H} 255\n").into_bytes();
            for px in &img {
                ppm.extend_from_slice(&[(px >> 16) as u8, (px >> 8) as u8, *px as u8]);
            }
            let _ = std::fs::write(format!("{dir}/frame_{frame:04}.ppm"), ppm);
        }
        if frame % 60 == 1 {
            // The latest frame as a PPM, for checking the demo without looking at the screen.
            let mut ppm = format!("P6 {W} {H} 255\n").into_bytes();
            for px in &img {
                ppm.extend_from_slice(&[(px >> 16) as u8, (px >> 8) as u8, *px as u8]);
            }
            let _ = std::fs::write("out/demo_frame.ppm", ppm);
        }
        unsafe {
            let s = SDL_GetWindowSurface(win);
            if s.is_null() {
                break;
            }
            let (sw, sh, pitch) = ((*s).w as usize, (*s).h as usize, (*s).pitch as usize);
            let dst = (*s).pixels as *mut u8;
            for y in 0..H.min(sh) {
                std::ptr::copy_nonoverlapping(img[y * W..].as_ptr() as *const u8, dst.add(y * pitch), W.min(sw) * 4);
            }
            SDL_UpdateWindowSurface(win);
        }
        std::thread::sleep(Duration::from_millis(12));
    }
    unsafe {
        SDL_DestroyWindow(win);
        SDL_Quit();
    }
    println!("{frame} frames; average submit-to-fence: clear {:.0} us, particles {:.0} us", sum_c / frame.max(1) as f64 * 1e6, sum_p / frame.max(1) as f64 * 1e6);
    Ok(())
}
