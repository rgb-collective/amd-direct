//! `image-view <capture dir> [stem...] [--out=DIR]`: pictures of what replayed dispatches wrote.
//!
//! Every named capture (or every capture of the directory) that writes an image is replayed on
//! the iGPU. Per written image three pictures of level 0 of its view go to the output directory
//! (out/view/images unless named): the image as the iGPU left it, the emulator's, and a map of
//! where the two differ, together with the first image the program read. They are written as
//! PPM and turned into captioned PNG files by tools/image_png.py, which also writes a 640x360
//! version of every picture of another size and one sheet per image with all of them.
//!
//! Floating-point and 5_9_9_9 images are shown tone-mapped (v / (1 + v), then sRGB-encoded);
//! normalized formats as stored; the caption says which.

use crate::amdgpu::Device;
use crate::image_replay::{self as img, Plans};
use crate::replay::{self, Capture, Options};
use amd_direct::tile::{self, Format, Level, View};

/// RGB bytes of one slice of a level, and how the values were mapped.
fn picture(format: &Format, level: &Level, slice: u32, dst_sel: u32) -> (Vec<u8>, &'static str) {
    if format.viewable() {
        let view = |dst_sel| View { dst_sel, exposure: 1.0, compress: format.is_hdr() };
        let rgb = tile::to_rgb8(format, level, slice, &view(dst_sel)).or_else(|_| tile::to_rgb8(format, level, slice, &view(tile::DST_SEL_XYZW)));
        if let Ok(rgb) = rgb {
            return (rgb, if format.is_hdr() { "tone-mapped v/(1+v), sRGB-encoded" } else { "shown as stored" });
        }
    }
    // Anything else: the first component's bits as an integer, scaled to the largest.
    let n = format.bytes as usize;
    let first = format.comps.first().map_or(8 * n.min(4) as u32, |c| c.bits as u32).min(32);
    let value = |e: &[u8]| {
        let mut b = [0u8; 4];
        b[..n.min(4)].copy_from_slice(&e[..n.min(4)]);
        (u32::from_le_bytes(b) as u64 & ((1u64 << first) - 1)) as f64
    };
    let most = level.slice(slice).chunks_exact(n).map(value).fold(1.0, f64::max);
    let rgb = level.slice(slice).chunks_exact(n).flat_map(|e| [(value(e) / most * 255.0) as u8; 3]).collect();
    (rgb, "first component as an integer, scaled to its largest value")
}

/// Black where two slices agree, dark grey where they are one unit of the stored format apart,
/// brighter with every doubling, white from 256 units. The scale is the same for every image.
fn difference(format: &Format, a: &Level, b: &Level, slice: u32) -> Vec<u8> {
    let n = format.bytes as usize;
    a.slice(slice)
        .chunks_exact(n)
        .zip(b.slice(slice).chunks_exact(n))
        .flat_map(|(x, y)| {
            let d = if x == y { 0.0 } else { img::unit_distance(format, x, y).iter().cloned().fold(0.0, f64::max) };
            let shade = if d == 0.0 { 0 } else { 64 + (191.0 * (d.max(1.0).log2() / 8.0).min(1.0)) as u8 };
            [shade; 3]
        })
        .collect()
}

fn script() -> String {
    let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.parent()?.parent()?.join("tools/image_png.py")));
    match beside {
        Some(p) if p.exists() => p.to_string_lossy().into_owned(),
        _ => "tools/image_png.py".into(),
    }
}

pub fn cmd(dev: &Device, dir: &str, only: &[String], o: &Options, out_dir: &str) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{out_dir}: {e}"))?;
    let space = replay::guest_space(dev)?;
    let plans = Plans::load(dir, o.plans.as_deref());
    // One line per picture for the converter: group, role, file, caption.
    let mut list = String::new();
    let mut pictures = 0;
    for stem in replay::list(dir)?.iter().filter(|s| only.is_empty() || only.contains(s)) {
        let c = match Capture::load(dir, stem) {
            Ok(c) => c,
            Err(e) => {
                println!("{stem}: unreadable: {e}");
                continue;
            }
        };
        if !c.images.iter().any(|i| !i.null && i.access.contains('w')) {
            if !only.is_empty() {
                println!("{stem}: writes no image");
            }
            continue;
        }
        if let Some(why) = c.unusable() {
            println!("{stem}: skipped: {why}");
            continue;
        }
        let out = match replay::replay(dev, &space, &c, o, &plans) {
            Ok(out) => out,
            Err(e) => {
                println!("{stem}: FAILED: {e}");
                continue;
            }
        };
        let tr = img::traits(&c);
        let ppm = |name: &str, level: &Level, rgb: &[u8]| -> Result<String, String> {
            let path = format!("{out_dir}/{name}.ppm");
            std::fs::write(&path, tile::ppm(level.cols, level.rows, rgb)).map_err(|e| format!("{path}: {e}"))?;
            Ok(path)
        };
        for i in &out.images {
            let v = img::judge(i, &out.reads, &tr);
            let ids = i.ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join("-");
            let group = format!("{stem}_image{ids}");
            let level = (i.tsharp.base_level() as usize).min(i.native.len() - 1);
            let (native, kyty) = (&i.native[level], &i.kyty[level]);
            let slice = i.tsharp.base_array().min(native.slices - 1);
            // A format the comparison reads the elements as has its own component order.
            let sel = if v.format.number == i.format.number { i.tsharp.dst_sel() } else { tile::DST_SEL_XYZW };
            let what = format!(
                "{} {}, {}{}",
                c.hash,
                img::describe(&i.tsharp, i.format),
                i.route,
                if v.format.number != i.format.number { format!(", read as {}", v.format.name) } else { String::new() }
            );
            let (rgb, how) = picture(v.format, native, slice, sel);
            list += &format!("{group}\tnative\t{}\t{stem} image {ids}, native on the iGPU: {what}; {how}. {}\n", ppm(&format!("{group}_native"), native, &rgb)?, v.text);
            let (rgb, how) = picture(v.format, kyty, slice, sel);
            list += &format!("{group}\temulator\t{}\t{stem} image {ids}, the emulator's: {what}; {how}.\n", ppm(&format!("{group}_emulator"), kyty, &rgb)?);
            let rgb = difference(v.format, native, kyty, slice);
            list += &format!(
                "{group}\tdifference\t{}\t{stem} image {ids}, native against the emulator's: {what}; black where equal, dark grey for one unit of the stored format, brighter per doubling, white from 256 ({}). {}\n",
                ppm(&format!("{group}_difference"), native, &rgb)?,
                img::unit_name(v.format),
                v.text
            );
            if let Some(r) = out.reads.first() {
                let level = &r.levels[(r.tsharp.base_level() as usize).min(r.levels.len() - 1)];
                let (rgb, how) = picture(r.format, level, r.tsharp.base_array().min(level.slices - 1), r.tsharp.dst_sel());
                list += &format!("{group}\tinput\t{}\t{stem}, the image the program reads: {}; {how}.\n", ppm(&format!("{group}_input"), level, &rgb)?, img::describe(&r.tsharp, r.format));
            }
            pictures += 1;
            println!("{group}: {}", v.text);
        }
    }
    let captions = format!("{out_dir}/captions.tsv");
    std::fs::write(&captions, list).map_err(|e| format!("{captions}: {e}"))?;
    if pictures == 0 {
        println!("no image-writing dispatch was replayed");
        return Ok(());
    }
    let tool = script();
    let status = std::process::Command::new("python3").args([tool.as_str(), captions.as_str(), "--remove"]).status().map_err(|e| format!("python3 {tool}: {e}"))?;
    if !status.success() {
        return Err(format!("python3 {tool} {captions} failed; the PPM files are in {out_dir}"));
    }
    println!("{pictures} images shown in {out_dir}");
    Ok(())
}
