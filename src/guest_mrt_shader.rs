//! Digest-checked lowering for the captured three-target fullscreen shaders.
//!
//! Both profiles support empty intervals and checked active material tables.

use crate::gfx::{MRT_GS_VGPRS, MRT_PS_VGPRS};
use crate::isa::check::program_insts;
use crate::isa::layout::{Target, lay_out, verify};
use crate::isa::rdna2;
use sha2::{Digest, Sha256};

pub const GS_DWORDS: usize = 60;
pub const PS_DWORDS: usize = 956;
pub const PS_AD33_DWORDS: usize = 920;
pub const FRAME_BYTES: usize = 0x84;

const GS_SHA256: [u8; 32] = [
    0x0e, 0x5d, 0x2c, 0xdc, 0x27, 0x4b, 0x9a, 0x75, 0x9a, 0xf2, 0xe6, 0xa7, 0xde, 0xd7, 0xba, 0x3d,
    0xe1, 0x3b, 0x92, 0x9b, 0x00, 0x5c, 0x88, 0x24, 0xf3, 0x87, 0x3c, 0xf6, 0x66, 0x01, 0x93, 0xdd,
];
pub(crate) const PS_SHA256: [u8; 32] = [
    0x82, 0x23, 0x8a, 0xda, 0xcb, 0x12, 0x9c, 0x7c, 0x9e, 0x4f, 0x44, 0x66, 0x7f, 0x93, 0xa0, 0x00,
    0x89, 0x22, 0xf1, 0xff, 0x4d, 0xec, 0xb4, 0xd7, 0x99, 0xfc, 0x72, 0x55, 0x72, 0xa1, 0xd9, 0xf1,
];
pub(crate) const PS_AD33_SHA256: [u8; 32] = [
    0xe7, 0xa4, 0xcf, 0x6b, 0xd8, 0xdb, 0x16, 0x47, 0x8a, 0xdc, 0x78, 0xed, 0x4b, 0x4d, 0x3a, 0x92,
    0xaa, 0x27, 0xdf, 0xcb, 0x2d, 0xe1, 0x33, 0x0a, 0x18, 0x02, 0xde, 0x04, 0x2f, 0x1b, 0x1d, 0x96,
];
const MATERIAL_BRANCH: usize = 0x3d;
const TEXTURE_RECORD_BYTES: u32 = 32;
const TEXTURE_RECORDS: usize = 131072;
const SAMPLER_RECORD_BYTES: usize = 16;
const SAMPLER_RECORDS: usize = 128;
const MATERIAL_RECORD_BYTES: usize = 0x130;
const F2F1_MATERIAL_FLAG_MASK: u32 = 0xbc60_8204;
const F2F1_LOOKAHEAD_FLAG_MASK: u32 = F2F1_MATERIAL_FLAG_MASK | 0x18;
const AD33_MAX_MATERIAL_RECORDS: u32 = 19;
const AD33_MATERIAL_FLAG_MASK: u32 = 0x3d60_9414;
/// Maximum distinct views supported by the native MRT draw's resource budget.
pub const MAX_MRT_TEXTURE_SLOTS: usize = 3 + 2 * AD33_MAX_MATERIAL_RECORDS as usize;
const ACTIVE_PS_VGPRS: u32 = 33;

struct PixelProfile {
    digest: [u8; 32],
    epilogue: usize,
    texture_offsets: [usize; 3],
    material_textures: [(usize, u32); 2],
    inline_samples: [(usize, [u32; 2]); 3],
}

const F2F1: PixelProfile = PixelProfile {
    digest: PS_SHA256,
    epilogue: 0x39e,
    texture_offsets: [0x20, 0x30, 0x40],
    material_textures: [(0x10, 21), (0x20, 22)],
    inline_samples: [
        (0x32, [0xf080_0f09, 0x01a2_0008]),
        (0x34, [0xf080_0f09, 0x01a6_0408]),
        (0x36, [0xf080_0709, 0x01a8_0c08]),
    ],
};
const AD33: PixelProfile = PixelProfile {
    digest: PS_AD33_SHA256,
    epilogue: 0x376,
    texture_offsets: [0x20, 0x40, 0x60],
    material_textures: [(0x20, 22), (0x40, 24)],
    inline_samples: [
        (0x32, [0xf080_0f09, 0x01a2_0408]),
        (0x34, [0xf080_0f09, 0x01a6_0008]),
        (0x36, [0xf080_0f09, 0x01a8_0808]),
    ],
};
const F2F1_TABLE_SAMPLES: [(usize, [u32; 2]); 5] = [
    (0xd4, [0xf080_0809, 0x0040_0908]),  // next row alpha
    (0x15a, [0xf080_0809, 0x0040_080f]), // current row alpha only (unreachable)
    (0x168, [0xf080_0f09, 0x0060_080f]), // current row +0x00, sampler +0x58
    (0x324, [0xf080_0309, 0x0040_030f]), // current row +0x10, sampler +0x5c
    (0x383, [0xf080_0f09, 0x0040_040f]), // current row +0x20, sampler +0x58
];
const AD33_TABLE_SAMPLES: [(usize, [u32; 2]); 5] = [
    (0xd5, [0xf080_0809, 0x0040_0c0c]),  // next row alpha
    (0x15a, [0xf080_0809, 0x0040_0710]), // current row alpha only (unreachable)
    (0x168, [0xf080_0f09, 0x0060_0c10]), // current row +0x00, sampler +0x58
    (0x321, [0xf080_0f09, 0x0040_0810]), // current row +0x20, sampler +0x58
    (0x354, [0xf080_0f09, 0x0040_0b10]), // current row +0x40, sampler +0x5c
];
const F2F1_SCALAR_SIGN_MOVES: [(usize, [u32; 2], [u32; 3]); 2] = [
    (
        0x11a,
        [0x7e2c_02f9, 0x0096_0600],
        [0xd51d_0016, 0x0001_fe00, 0x8000_0000],
    ),
    (
        0x11c,
        [0x7e2a_02f9, 0x0096_0601],
        [0xd51d_0015, 0x0001_fe01, 0x8000_0000],
    ),
];
const AD33_SCALAR_SIGN_MOVES: [(usize, [u32; 2], [u32; 3]); 2] = [
    F2F1_SCALAR_SIGN_MOVES[0],
    (
        0x11c,
        [0x7e1e_02f9, 0x0096_0601],
        [0xd51d_000f, 0x0001_fe01, 0x8000_0000],
    ),
];
const GFX1036_LAYOUT: Target = Target {
    s_branch: 0xbf82_0000,
    code_end: 0xbf9f_0000,
};

pub struct LoweredMrt {
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
    /// Global texture table slots in MRT export order.
    pub texture_slots: [u32; 3],
}

pub struct ActiveInputs<'a> {
    pub side: u32,
    pub frame: &'a [u8],
    pub global: &'a [u8],
    pub srt: &'a [u8],
    pub materials: &'a [u8],
    pub samplers: &'a [u8],
}

pub struct LoweredActiveMrt {
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
    /// All sampled global texture table slots, sorted and deduplicated.
    pub texture_slots: Vec<u32>,
}

pub(crate) fn matches_shader(words: &[u32], dwords: usize, sha256: [u8; 32]) -> bool {
    if words.len() != dwords {
        return false;
    }
    let mut digest = Sha256::new();
    for word in words {
        digest.update(word.to_le_bytes());
    }
    <[u8; 32]>::from(digest.finalize()) == sha256
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn frame_slots(frame: &[u8], side: u32, profile: &PixelProfile) -> Result<[u32; 3], String> {
    if frame.len() != FRAME_BYTES || !(1..=16384).contains(&side) {
        return Err("MRT shader requires the complete frame control and a valid extent".into());
    }
    let word = |offset| word(frame, offset);
    if word(0x10) != side {
        return Err("MRT shader frame extent differs from the output".into());
    }
    let slots = profile.texture_offsets.map(word);
    if slots
        .iter()
        .any(|slot| slot.checked_mul(TEXTURE_RECORD_BYTES).is_none())
    {
        return Err("MRT shader texture table byte offset would wrap".into());
    }
    Ok(slots)
}

fn validate_frame(frame: &[u8], side: u32, profile: &PixelProfile) -> Result<[u32; 3], String> {
    let slots = frame_slots(frame, side, profile)?;
    let start = word(frame, 0x78);
    let end = word(frame, 0x7c);
    if start != end || end > word(frame, 0) {
        return Err("MRT shader frame does not skip the verified material loop".into());
    }
    Ok(slots)
}

pub(crate) fn validate_vsharp(raw: &[u8], stride: usize, count: usize) -> Result<(), String> {
    let base = u64::from(word(raw, 0)) | (u64::from(word(raw, 4) & 0xffff) << 32);
    if base == 0
        || !base.is_multiple_of(16)
        || base + (stride * count) as u64 > 1 << 48
        || word(raw, 4) >> 16 != stride as u32
        || word(raw, 8) != count as u32
        || word(raw, 12) != 0x5204
    {
        return Err(
            "MRT shader buffer descriptor differs from the verified extent or flags".into(),
        );
    }
    Ok(())
}

pub fn supports_active_material_count(ps_dwords: usize, count: u32) -> bool {
    matches!(
        (ps_dwords, count),
        (PS_DWORDS, 1..=3) | (PS_AD33_DWORDS, 1..=AD33_MAX_MATERIAL_RECORDS)
    )
}

fn active_layout(
    inputs: &ActiveInputs<'_>,
    profile: &PixelProfile,
) -> Result<([u32; 3], usize, bool), String> {
    let slots = frame_slots(inputs.frame, inputs.side, profile)?;
    let count = word(inputs.frame, 0);
    let interval = (word(inputs.frame, 0x78), word(inputs.frame, 0x7c));
    let f2f1 = match (profile.digest, count, interval) {
        (PS_SHA256, 1..=3, (0, end)) if end == count => true,
        (PS_AD33_SHA256, 1..=AD33_MAX_MATERIAL_RECORDS, (0, end)) if end == count => false,
        _ => return Err("MRT shader active material interval differs from the capture".into()),
    };
    let count = count as usize;
    if inputs.global.len() != 32
        || inputs.srt.len() != 24
        || inputs.materials.len() != count * MATERIAL_RECORD_BYTES
        || inputs.samplers.len() != SAMPLER_RECORDS * SAMPLER_RECORD_BYTES
    {
        return Err("MRT shader active material data extent differs from the capture".into());
    }
    validate_vsharp(&inputs.global[..16], SAMPLER_RECORD_BYTES, SAMPLER_RECORDS)?;
    validate_vsharp(
        &inputs.global[16..],
        TEXTURE_RECORD_BYTES as usize,
        TEXTURE_RECORDS,
    )?;
    validate_vsharp(inputs.srt, MATERIAL_RECORD_BYTES, count)?;
    let frame_address = u64::from_le_bytes(inputs.srt[16..24].try_into().unwrap());
    if frame_address == 0
        || !frame_address.is_multiple_of(4)
        || frame_address > (1 << 48) - FRAME_BYTES as u64
    {
        return Err("MRT shader has an invalid frame pointer".into());
    }
    Ok((slots, count, f2f1))
}

fn active_slots(inputs: &ActiveInputs<'_>, profile: &PixelProfile) -> Result<Vec<u32>, String> {
    let (frame_slots, count, f2f1) = active_layout(inputs, profile)?;
    let mut slots = frame_slots.to_vec();
    let check_sampler = |slot: u32, controls: &[u32]| {
        let base = slot as usize * SAMPLER_RECORD_BYTES;
        slot < SAMPLER_RECORDS as u32
            && controls.contains(&word(inputs.samplers, base))
            && [4, 8, 12].map(|offset| word(inputs.samplers, base + offset))
                == [0x00ff_f000, 0x0a50_0000, 0]
    };
    // The shared loop below checks lookahead bit 2 and each profile's baked
    // fields. F2F1 bit 31 inverts the lookahead alpha with no new read; bits 9
    // and 15 are unused. AD33 bit 10 changes a coordinate and bits 4, 12, 15
    // and 21 are unused. Bits 26–29 change post-sample color in both profiles.
    const ROW_ERROR: &str =
        "MRT shader material flags or sampler selectors differ from the capture";
    if !f2f1 {
        for row in inputs.materials.chunks_exact(MATERIAL_RECORD_BYTES) {
            let flags = word(row, 0x50);
            // AD33 selects 1-alpha when the lookahead sign bit is set.
            let allowed_flags = AD33_MATERIAL_FLAG_MASK | if flags & 4 != 0 { 1 << 31 } else { 0 };
            if flags & !allowed_flags != 0
                || !check_sampler(word(row, 0x58), &[0, 0x06, 0x30, 0x36])
                || !check_sampler(word(row, 0x5c), &[0x02, 0x12])
            {
                return Err(ROW_ERROR.into());
            }
        }
    }
    let row = |index: usize| {
        let offset = index * MATERIAL_RECORD_BYTES;
        &inputs.materials[offset..offset + MATERIAL_RECORD_BYTES]
    };
    let mut index = 0;
    while index < count {
        let current = row(index);
        let flags = word(current, 0x50);
        if f2f1
            && (flags & !F2F1_MATERIAL_FLAG_MASK != 0
                || [word(current, 0x58), word(current, 0x5c)] != [11, 14])
        {
            return Err(ROW_ERROR.into());
        }
        if !f2f1 && flags & 4 != 0 {
            return Err("AD33 alpha-only material must follow a color row".into());
        }
        let next = index + 1;
        // Lookahead consumes the next row whenever its bit 2 is set. The alpha
        // sample is conditional on the next row's weight; the loop still skips
        // that row when the weight is zero.
        index = if next < count && word(row(next), 0x50) & 4 != 0 {
            let lookahead = row(next);
            // F2F1 ignores bits 3 and 4 on the consumed alpha row.
            if f2f1 && word(lookahead, 0x50) & !F2F1_LOOKAHEAD_FLAG_MASK != 0 {
                return Err(ROW_ERROR.into());
            }
            let weight = f32::from_bits(word(lookahead, 0xac));
            if !weight.is_finite() {
                return Err("MRT shader lookahead weight must be finite".into());
            }
            if weight != 0.0 {
                if f2f1 {
                    let sampler = word(lookahead, 0x58);
                    let valid = match sampler {
                        0 => check_sampler(sampler, &[0]),
                        11 => check_sampler(sampler, &[0x36]),
                        _ => false,
                    };
                    if !valid {
                        return Err(ROW_ERROR.into());
                    }
                }
                slots.push(word(lookahead, 0));
            }
            next + 1
        } else {
            next
        };
        // Each measured current row samples RGBA from +0x00. Each shader's
        // other channels can select either a texture or in-row packed data.
        slots.push(word(current, 0));
        for (offset, baked_bit) in profile.material_textures {
            if flags & (1 << baked_bit) == 0 {
                slots.push(word(current, offset));
            }
        }
    }
    if f2f1 && (!check_sampler(11, &[0x36]) || !check_sampler(14, &[0x12])) {
        return Err(
            "MRT shader selected sampler differs from its canonical captured control".into(),
        );
    }
    if slots
        .iter()
        .any(|&slot| slot == 0 || slot as usize >= TEXTURE_RECORDS)
    {
        return Err("MRT shader selected texture is outside the verified global table".into());
    }
    slots.sort_unstable();
    slots.dedup();
    if slots.len() > MAX_MRT_TEXTURE_SLOTS {
        return Err("MRT shader selected more textures than the verified draw budget".into());
    }
    Ok(slots)
}

fn normalize_sample(mut words: [u32; 2], expected: [u32; 2]) -> Result<[u32; 2], String> {
    if words != expected {
        return Err("MRT shader sample differs from the verified instruction".into());
    }
    words[0] &= !1;
    Ok(words)
}

pub(crate) fn lower_verified(
    gs: &[u32],
    ps: &[u32],
    ps_vgprs: u32,
) -> Result<(rdna2::Lowered, rdna2::Lowered), String> {
    let geometry = lower_fullscreen_geometry(gs)?;
    let pixel = rdna2::lower(ps)?;
    rdna2::verify(ps, &pixel)?;
    if pixel.vgprs > ps_vgprs || pixel.image_sample_adjustments != 0 {
        return Err("MRT shader lowering differs from the verified profile".into());
    }
    Ok((geometry, pixel))
}

pub(crate) fn lower_fullscreen_geometry(gs: &[u32]) -> Result<rdna2::Lowered, String> {
    if !matches_shader(gs, GS_DWORDS, GS_SHA256) {
        return Err("fullscreen geometry shader differs from the capture".into());
    }
    let geometry = rdna2::lower(gs)?;
    rdna2::verify(gs, &geometry)?;
    if geometry.vgprs > MRT_GS_VGPRS || geometry.mads != 2 || geometry.image_sample_adjustments != 0
    {
        return Err("fullscreen geometry lowering differs from the verified profile".into());
    }
    Ok(geometry)
}

/// Lowers the exact archived GS and PS for a checked no-material frame.
///
/// Submitting the result requires binding the same frame bytes and side.
/// The caller validates the SRT and global V#s, the returned slot records and
/// their image backing, and every shader and attachment BO before submission.
pub fn lower(gs: &[u32], ps: &[u32], frame: &[u8], side: u32) -> Result<LoweredMrt, String> {
    let profile = match ps.len() {
        PS_DWORDS => &F2F1,
        PS_AD33_DWORDS => &AD33,
        _ => return Err("MRT pixel shader size differs from the captured shaders".into()),
    };
    if !matches_shader(ps, ps.len(), profile.digest) {
        return Err("MRT shader pair differs from the archived capture".into());
    }
    let texture_slots = validate_frame(frame, side, profile)?;
    // The exact PS loads its interval from frame+0x78 into s[46:47].
    // Equal endpoints take the branch over the entire loop. No retained
    // instruction references the removed words or a PC-relative address.
    let mut pixel_words: Vec<_> = ps[..MATERIAL_BRANCH]
        .iter()
        .chain(&ps[profile.epilogue..])
        .copied()
        .collect();
    // On the straight-line path to these exact sites, the inline sampler is
    // [0, 0x00fff000, 0x05000000, 0]. The literal S_MOV_B64 at DW 0x13
    // defines s54:s55 and no subsequent instruction writes either register.
    // Guest Adjust has no effect on its zero fourth word. Check both encoded
    // operands so the rewrite is specific to these three inline samples.
    if pixel_words[0x13..0x15] != [0xbeb6_04ff, 0x0500_0000] {
        return Err("MRT shader inline sampler differs from the verified program".into());
    }
    for (offset, expected) in profile.inline_samples {
        let instruction = &mut pixel_words[offset..offset + 2];
        let normalized = normalize_sample((&*instruction).try_into().unwrap(), expected)?;
        instruction.copy_from_slice(&normalized);
    }
    let (geometry, pixel) = lower_verified(gs, &pixel_words, MRT_PS_VGPRS)?;
    Ok(LoweredMrt {
        geometry,
        pixel,
        texture_slots,
    })
}

/// Lowers the captured MRT shaders with checked active material intervals.
///
/// Submission requires the same frame, material and sampler bytes, the checked V#
/// layouts, and native images at every returned slot. The caller owns pointer
/// relocation, image provenance, BO bounds and synchronization. Reserve at least
/// 36 pixel VGPRs for this program.
pub fn lower_active(
    gs: &[u32],
    ps: &[u32],
    inputs: ActiveInputs<'_>,
) -> Result<LoweredActiveMrt, String> {
    lower_active_program(gs, ps, |profile| active_slots(&inputs, profile))
}

/// Lowers F2F1 or AD33 with slots selected on Radeon from immutable snapshots.
/// The callback runs after shader authentication and fixed resource validation.
///
/// # Safety
/// The callback must prove the same frame, material and sampler bytes that will
/// be bound to the draw. Its result must list every reachable image slot and
/// prove every material and sampler access, including the lookahead branch.
pub unsafe fn lower_active_with_gpu_slots(
    gs: &[u32],
    ps: &[u32],
    inputs: ActiveInputs<'_>,
    select: impl FnOnce() -> Result<Vec<u32>, String>,
) -> Result<LoweredActiveMrt, String> {
    lower_active_program(gs, ps, |profile| {
        if inputs.side != 256 {
            return Err("MRT native material selection requires the verified frame side".into());
        }
        let (required, count, _) = active_layout(&inputs, profile)?;
        let in_range = |slot: &u32| *slot != 0 && (*slot as usize) < TEXTURE_RECORDS;
        if !required.iter().all(in_range) {
            return Err("MRT frame selects an out-of-range texture".into());
        }
        let mut slots = select()?;
        if !slots.iter().all(in_range) {
            return Err("MRT native selection returned an out-of-range texture".into());
        }
        slots.sort_unstable();
        slots.dedup();
        if slots.len() > (3 + count * 3).min(MAX_MRT_TEXTURE_SLOTS)
            || required
                .iter()
                .any(|slot| slots.binary_search(slot).is_err())
        {
            return Err("MRT native selection returned an invalid slot set".into());
        }
        Ok(slots)
    })
}

fn lower_active_program(
    gs: &[u32],
    ps: &[u32],
    select: impl FnOnce(&PixelProfile) -> Result<Vec<u32>, String>,
) -> Result<LoweredActiveMrt, String> {
    let (profile, samples, sign_moves) = match ps.len() {
        PS_DWORDS => (&F2F1, &F2F1_TABLE_SAMPLES, &F2F1_SCALAR_SIGN_MOVES),
        PS_AD33_DWORDS => (&AD33, &AD33_TABLE_SAMPLES, &AD33_SCALAR_SIGN_MOVES),
        _ => return Err("MRT active shader size differs from the capture".into()),
    };
    if !matches_shader(gs, GS_DWORDS, GS_SHA256) || !matches_shader(ps, ps.len(), profile.digest) {
        return Err("MRT active shader pair differs from the capture".into());
    }
    if ps[0x13..0x15] != [0xbeb6_04ff, 0x0500_0000] {
        return Err("MRT shader inline sampler differs from the verified program".into());
    }
    let texture_slots = select(profile)?;
    let sites = profile.inline_samples.iter().chain(samples);
    let (projection, branches) = relayout_fullscreen_pixel(ps, sites, sign_moves)?;
    let (geometry, pixel) = lower_verified(gs, &projection, MRT_PS_VGPRS)?;
    if pixel.vgprs != ACTIVE_PS_VGPRS || pixel.branches != branches {
        return Err("MRT active shader register or branch layout differs from the capture".into());
    }
    Ok(LoweredActiveMrt {
        geometry,
        pixel,
        texture_slots,
    })
}

type ScalarSignMove = (usize, [u32; 2], [u32; 3]);

/// Relays branches after exact sample and scalar sign-move substitutions.
/// Callers verify the shader digest and every reachable sampler first.
pub(crate) fn relayout_fullscreen_pixel<'a>(
    ps: &[u32],
    sites: impl Iterator<Item = &'a (usize, [u32; 2])> + Clone,
    sign_moves: &[ScalarSignMove],
) -> Result<(Vec<u32>, usize), String> {
    let (instructions, complete) = program_insts(ps);
    if !complete {
        return Err("MRT shader lacks a complete instruction stream".into());
    }
    let mut pieces = Vec::with_capacity(instructions.len());
    for (at, inst) in &instructions {
        let source = &ps[*at..*at + inst.len_dwords()];
        if let Some((_, expected)) = sites.clone().find(|(site, _)| site == at) {
            pieces.push(
                normalize_sample(
                    source.try_into().map_err(|_| "MRT sample size changed")?,
                    *expected,
                )?
                .to_vec(),
            );
        } else if let Some((_, expected, xor)) = sign_moves.iter().find(|(site, _, _)| site == at) {
            if source != expected {
                return Err(
                    "MRT shader scalar SDWA negate differs from the verified program".into(),
                );
            }
            // VOP3 XOR applies the original sign-bit flip even for signed zero and NaN.
            pieces.push(xor.to_vec());
        } else {
            pieces.push(source.to_vec());
        }
    }
    let (last, instruction) = instructions.last().ok_or("MRT shader is empty")?;
    let end = last + instruction.len_dwords();
    let projection = lay_out(&instructions, end, &ps[end..], pieces, &GFX1036_LAYOUT)?;
    verify(&instructions, end, &ps[end..], &projection, &GFX1036_LAYOUT)?;
    Ok((projection.code, projection.branches))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATERIAL_FLAGS: [u32; 3] = [0x0040_0200, 0, 0];
    const TWO_MATERIAL_FLAGS: [u32; 2] = [0x0060_0200, 0x8000_0004];
    const TWO_MATERIAL_SAMPLED_FLAGS: [u32; 2] = [0x0040_0200, 0x0000_0004];

    fn fixture(profile: &PixelProfile) -> [u8; FRAME_BYTES] {
        let mut frame = [0; FRAME_BYTES];
        frame[0x10..0x14].copy_from_slice(&256u32.to_le_bytes());
        for (slot, offset) in profile.texture_offsets.into_iter().enumerate() {
            frame[offset..offset + 4].copy_from_slice(&(slot as u32).to_le_bytes());
        }
        frame
    }

    #[test]
    fn frame_proof_requires_the_loop_to_be_empty_and_indices_to_fit() {
        for profile in [&F2F1, &AD33] {
            let mut frame = fixture(profile);
            assert_eq!(validate_frame(&frame, 256, profile).unwrap(), [0, 1, 2]);
            assert!(validate_frame(&frame, 512, profile).is_err());
            assert!(validate_frame(&frame[..0x80], 256, profile).is_err());
            frame[0..4].copy_from_slice(&1u32.to_le_bytes());
            frame[0x7c..0x80].copy_from_slice(&1u32.to_le_bytes());
            assert!(validate_frame(&frame, 256, profile).is_err());
            frame[0x78..0x7c].copy_from_slice(&1u32.to_le_bytes());
            assert_eq!(validate_frame(&frame, 256, profile).unwrap(), [0, 1, 2]);
            frame[0x20..0x24].copy_from_slice(&(1u32 << 27).to_le_bytes());
            assert!(validate_frame(&frame, 256, profile).is_err());
        }
    }

    #[test]
    #[ignore = "requires the private archived frame 921 shader pair"]
    fn archived_shaders_lower_the_checked_no_material_path() {
        check_capture("PS_f2f1007c76e2654f.bin", &F2F1);
    }

    #[test]
    #[ignore = "requires the private captured second fullscreen MRT shader pair"]
    fn second_shaders_lower_the_checked_no_material_path() {
        check_capture("PS_ad33a0d94e8c3611.bin", &AD33);
    }

    #[test]
    fn active_proof_requires_the_checked_rows_and_samplers() {
        fn words(bytes: &mut [u8], offset: usize, values: &[u32]) {
            for (word, value) in bytes[offset..].chunks_exact_mut(4).zip(values) {
                word.copy_from_slice(&value.to_le_bytes());
            }
        }
        let mut frame = fixture(&F2F1);
        words(&mut frame, 0, &[3]);
        words(&mut frame, 0x7c, &[3]);
        for (slot, offset) in F2F1.texture_offsets.into_iter().enumerate() {
            words(&mut frame, offset, &[9 + slot as u32]);
        }
        let mut global = [0; 32];
        words(&mut global, 0, &[0x1000, 16 << 16, 128, 0x5204]);
        words(&mut global, 16, &[0x2000, 32 << 16, 131072, 0x5204]);
        let mut srt = [0; 24];
        words(&mut srt, 0, &[0x3000, 0x130 << 16, 3, 0x5204, 0x4000, 0]);
        let mut materials = [0; MATERIAL_RECORD_BYTES * MATERIAL_FLAGS.len()];
        for (row, flags) in materials
            .chunks_exact_mut(MATERIAL_RECORD_BYTES)
            .zip(MATERIAL_FLAGS)
        {
            words(row, 0, &[20]);
            words(row, 0x10, &[21]);
            words(row, 0x20, &[22]);
            words(row, 0x50, &[flags]);
            words(row, 0x58, &[11, 14]);
        }
        // The first row uses a baked color, so its inactive index is not bound.
        words(&mut materials, 0x20, &[u32::MAX]);
        let mut samplers = [0; SAMPLER_RECORD_BYTES * SAMPLER_RECORDS];
        words(&mut samplers, 0, &[0, 0x00ff_f000, 0x0a50_0000, 0]);
        words(&mut samplers, 11 * 16, &[0x36, 0x00ff_f000, 0x0a50_0000, 0]);
        words(&mut samplers, 14 * 16, &[0x12, 0x00ff_f000, 0x0a50_0000, 0]);
        words(&mut samplers, 13 * 16, &[0x06, 0x00ff_f000, 0x0a50_0000, 0]);
        words(&mut samplers, 16 * 16, &[0x02, 0x00ff_f000, 0x0a50_0000, 0]);
        let check = |materials: &[u8], samplers: &[u8]| {
            active_slots(
                &ActiveInputs {
                    side: 256,
                    frame: &frame,
                    global: &global,
                    srt: &srt,
                    materials,
                    samplers,
                },
                &F2F1,
            )
        };
        assert_eq!(
            check(&materials, &samplers).unwrap(),
            [9, 10, 11, 20, 21, 22]
        );
        let mut bad_materials = materials;
        words(&mut bad_materials, MATERIAL_RECORD_BYTES + 0x50, &[1 << 25]);
        assert!(check(&bad_materials, &samplers).is_err());
        words(&mut bad_materials, MATERIAL_RECORD_BYTES + 0x50, &[0]);
        words(&mut bad_materials, MATERIAL_RECORD_BYTES + 0x20, &[131072]);
        assert!(check(&bad_materials, &samplers).is_err());
        let mut bad_samplers = samplers;
        words(&mut bad_samplers, 11 * 16 + 12, &[1 << 12]);
        assert!(check(&materials, &bad_samplers).is_err());

        words(&mut frame, 0, &[2]);
        words(&mut frame, 0x7c, &[2]);
        words(&mut srt, 8, &[2]);
        let mut materials = [0; MATERIAL_RECORD_BYTES * TWO_MATERIAL_FLAGS.len()];
        for (index, (row, flags)) in materials
            .chunks_exact_mut(MATERIAL_RECORD_BYTES)
            .zip(TWO_MATERIAL_FLAGS)
            .enumerate()
        {
            words(row, 0, &[20 + index as u32]);
            words(row, 0x10, &[u32::MAX]);
            words(row, 0x20, &[u32::MAX]);
            words(row, 0x50, &[flags]);
            words(row, 0x58, &[11, 14]);
        }
        let check_with_samplers = |materials: &[u8], samplers: &[u8]| {
            active_slots(
                &ActiveInputs {
                    side: 256,
                    frame: &frame,
                    global: &global,
                    srt: &srt,
                    materials,
                    samplers,
                },
                &F2F1,
            )
        };
        let check = |materials: &[u8]| check_with_samplers(materials, &samplers);
        let weight = MATERIAL_RECORD_BYTES + 0xac;
        words(&mut materials, weight, &[0.95f32.to_bits()]);
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20, 21]);
        words(&mut materials, 0x50, &[0x0060_8200]);
        words(&mut materials, MATERIAL_RECORD_BYTES + 0x50, &[4]);
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20, 21]);
        words(&mut materials, weight, &[(-0.0f32).to_bits()]);
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20]);
        words(&mut materials, weight, &[f32::NAN.to_bits()]);
        assert!(check(&materials).is_err());

        // The second measured two-row tuple permits the +0x10 texture
        // sample and uninverted lookahead, while retaining the baked +0x20.
        words(&mut materials, weight, &[0.65f32.to_bits()]);
        words(&mut materials, 0x10, &[22]);
        words(&mut materials, 0x50, &TWO_MATERIAL_SAMPLED_FLAGS[..1]);
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20, 21, 22]);
        words(
            &mut materials,
            MATERIAL_RECORD_BYTES + 0x50,
            &TWO_MATERIAL_SAMPLED_FLAGS[1..],
        );
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20, 21, 22]);
        words(&mut materials, 0x10, &[u32::MAX]);
        assert!(check(&materials).is_err());
        words(&mut materials, 0x10, &[22]);
        words(&mut materials, MATERIAL_RECORD_BYTES + 0x58, &[14]);
        assert!(check(&materials).is_err());

        // A consumed alpha row uses its own wrapping sampler and never reads +0x5c.
        let following_flags = MATERIAL_RECORD_BYTES + 0x50;
        let following_primary = MATERIAL_RECORD_BYTES + 0x58;
        words(&mut materials, following_flags, &[0x1c]);
        words(&mut materials, following_primary, &[0, u32::MAX]);
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20, 21, 22]);
        let mut bad_wrap = samplers;
        words(&mut bad_wrap, 0, &[0x36]);
        assert!(check_with_samplers(&materials, &bad_wrap).is_err());
        words(&mut materials, following_primary, &[u32::MAX]);
        assert!(check(&materials).is_err());
        words(&mut materials, weight, &[0]);
        assert_eq!(check(&materials).unwrap(), [9, 10, 11, 20, 22]);
        words(&mut materials, following_flags, &[0x18]);
        assert!(check(&materials).is_err());
        words(
            &mut materials,
            following_flags,
            &TWO_MATERIAL_SAMPLED_FLAGS[1..],
        );
        words(&mut materials, 0x50, &[0x0040_0218]);
        assert!(check(&materials).is_err());

        // With count one, the shader's next-row test at DWORD 0x92 bypasses
        // lookahead before loading any fields from a second record.
        words(&mut frame, 0, &[1]);
        words(&mut frame, 0x7c, &[1]);
        words(&mut srt, 8, &[1]);
        words(&mut materials, 0x50, &[0x0060_8200]);
        words(&mut materials, 0x10, &[u32::MAX]);
        words(&mut materials, 0x20, &[u32::MAX]);
        assert_eq!(
            active_slots(
                &ActiveInputs {
                    side: 256,
                    frame: &frame,
                    global: &global,
                    srt: &srt,
                    materials: &materials[..MATERIAL_RECORD_BYTES],
                    samplers: &samplers,
                },
                &F2F1,
            )
            .unwrap(),
            [9, 10, 11, 20]
        );
        assert!(supports_active_material_count(PS_DWORDS, 1));
        assert!(!supports_active_material_count(PS_DWORDS, 4));

        let mut frame = fixture(&AD33);
        words(&mut frame, 0, &[AD33_MAX_MATERIAL_RECORDS]);
        words(&mut frame, 0x7c, &[AD33_MAX_MATERIAL_RECORDS]);
        words(&mut srt, 8, &[AD33_MAX_MATERIAL_RECORDS]);
        for (slot, offset) in AD33.texture_offsets.into_iter().enumerate() {
            words(&mut frame, offset, &[9 + slot as u32]);
        }
        let mut materials = [0; MATERIAL_RECORD_BYTES * AD33_MAX_MATERIAL_RECORDS as usize];
        let observed = [0x0140_0000, 0x0040_0400, 0x0040_0000, 0x0140_0400];
        for (index, row) in materials
            .chunks_exact_mut(MATERIAL_RECORD_BYTES)
            .enumerate()
        {
            let role = index % observed.len();
            words(row, 0, &[20 + role as u32]);
            words(row, 0x20, &[u32::MAX]);
            words(
                row,
                0x40,
                &[if observed[role] & (1 << 24) != 0 {
                    u32::MAX
                } else {
                    24
                }],
            );
            words(row, 0x50, &[observed[role]]);
            words(row, 0x58, &[11, 14]);
        }
        let check = |frame: &[u8], materials: &[u8]| {
            active_slots(
                &ActiveInputs {
                    side: 256,
                    frame,
                    global: &global,
                    srt: &srt,
                    materials,
                    samplers: &samplers,
                },
                &AD33,
            )
        };
        assert_eq!(
            check(&frame, &materials).unwrap(),
            [9, 10, 11, 20, 21, 22, 23, 24]
        );
        // The captured mixed AD33 flags enable +0x20 on the second of these
        // rows. Use a distinct texture there to verify that it is enumerated.
        for (index, flags) in [0x0060_8000, 0x0800_0400, 0x0140_1000]
            .into_iter()
            .enumerate()
        {
            let base = index * MATERIAL_RECORD_BYTES;
            words(&mut materials, base + 0x50, &[flags]);
            words(&mut materials, base + 0x40, &[24]);
        }
        let sampled = MATERIAL_RECORD_BYTES + 0x20;
        words(&mut materials, sampled, &[25]);
        words(&mut materials, 0x50, &[0x0060_8010]);
        words(&mut materials, 0x58, &[13, 16]);
        assert_eq!(
            check(&frame, &materials).unwrap(),
            [9, 10, 11, 20, 21, 22, 23, 24, 25]
        );
        let last = (AD33_MAX_MATERIAL_RECORDS as usize - 1) * MATERIAL_RECORD_BYTES;
        words(&mut materials, last, &[26]);
        words(&mut materials, last + 0x50, &[0x8000_0004]);
        words(&mut materials, last + 0xac, &[0.99f32.to_bits()]);
        assert_eq!(
            check(&frame, &materials).unwrap(),
            [9, 10, 11, 20, 21, 22, 23, 24, 25, 26]
        );
        words(&mut materials, last + 0xac, &[0]);
        assert_eq!(
            check(&frame, &materials).unwrap(),
            [9, 10, 11, 20, 21, 22, 23, 24, 25]
        );
        words(&mut materials, last + 0x50, &[0x8000_0000]);
        assert!(check(&frame, &materials).is_err());
        words(&mut materials, 0x50, &[4]);
        assert!(check(&frame, &materials).is_err());
        words(&mut materials, 0x50, &[0x0060_8010]);
        words(&mut materials, 0x5c, &[128]);
        assert!(check(&frame, &materials).is_err());
        words(&mut materials, 0x5c, &[16]);
        words(&mut materials, sampled, &[0]);
        assert!(check(&frame, &materials).is_err());
        words(&mut materials, sampled, &[25]);
        words(&mut frame, 0x78, &[1]);
        assert!(check(&frame, &materials).is_err());
        words(&mut frame, 0x78, &[0]);
        words(&mut materials, MATERIAL_RECORD_BYTES + 0x50, &[0x0140_0800]);
        assert!(check(&frame, &materials).is_err());
        for (index, row) in materials
            .chunks_exact_mut(MATERIAL_RECORD_BYTES)
            .enumerate()
        {
            let slot = 20 + index as u32 * 3;
            words(row, 0, &[slot]);
            words(row, 0x20, &[slot + 1]);
            words(row, 0x40, &[slot + 2]);
            words(row, 0x50, &[0]);
        }
        assert!(
            check(&frame, &materials)
                .unwrap_err()
                .contains("draw budget")
        );
        assert!(supports_active_material_count(
            PS_AD33_DWORDS,
            AD33_MAX_MATERIAL_RECORDS
        ));
        assert!(!supports_active_material_count(
            PS_AD33_DWORDS,
            AD33_MAX_MATERIAL_RECORDS + 1
        ));
    }

    fn captured_f2f1(env: &str) -> LoweredActiveMrt {
        let path = std::path::PathBuf::from(std::env::var_os(env).unwrap());
        let read = |name| std::fs::read(path.join(name)).unwrap();
        let read_words = |name| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_words("GS_12a47bd513e9932f.bin");
        let ps = read_words("PS_f2f1007c76e2654f.bin");
        lower_active(
            &gs,
            &ps,
            ActiveInputs {
                side: 256,
                frame: &read("mrt-frame.bin")[..FRAME_BYTES],
                global: &read("mrt-global-vsharp.bin"),
                srt: &read("mrt-ps-srt.bin"),
                materials: &read("mrt-material-before.storage.bin"),
                samplers: &read("mrt-global-samplers-before.storage.bin"),
            },
        )
        .unwrap()
    }

    #[test]
    #[ignore = "requires the private captured active MRT shader and resources"]
    fn captured_first_shader_lowers_with_all_checked_active_slots() {
        let lowered = captured_f2f1("AMD_DIRECT_MRT_CAPTURE");
        assert_eq!(
            lowered.texture_slots,
            [9, 11, 18, 27424, 27425, 27426, 27427]
        );
        assert_eq!(lowered.pixel.vgprs, 33);
        assert_eq!(lowered.pixel.mads, 116);
        assert_eq!(lowered.pixel.branches, 39);
        let (instructions, complete) = program_insts(&lowered.pixel.code);
        assert!(complete);
        assert_eq!(
            instructions
                .iter()
                .filter(|(_, inst)| inst.format == crate::isa::Format::Mimg && inst.op == 0x20)
                .count(),
            8
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|(_, inst)| inst.format == crate::isa::Format::Exp)
                .count(),
            3
        );
    }

    #[test]
    #[ignore = "requires the two-row F2F1 sampled-material capture"]
    fn captured_sampled_two_rows_include_normal_and_uninverted_alpha_textures() {
        let lowered = captured_f2f1("AMD_DIRECT_MRT_SAMPLED_TWO_ROW_CAPTURE");
        assert_eq!(lowered.texture_slots, [9, 11, 18, 18031, 18032, 18033]);
        assert_eq!(
            (
                lowered.pixel.vgprs,
                lowered.pixel.mads,
                lowered.pixel.branches
            ),
            (33, 116, 39),
        );
    }

    #[test]
    #[ignore = "requires the captured F2F1 wrapping alpha lookahead"]
    fn captured_two_rows_use_wrapping_lookahead_sampler() {
        let lowered = captured_f2f1("AMD_DIRECT_MRT_WRAP_LOOKAHEAD_CAPTURE");
        assert_eq!(lowered.texture_slots, [9, 11, 18, 20579, 20580, 20581]);
    }

    fn check_capture(filename: &str, profile: &PixelProfile) {
        let path = std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_MRT_CAPTURE").unwrap());
        let read_words = |name| {
            std::fs::read(path.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_words("GS_12a47bd513e9932f.bin");
        let mut ps = read_words(filename);
        assert_eq!(ps[MATERIAL_BRANCH] & !0xffff, 0xbf84_0000);
        assert_eq!(
            MATERIAL_BRANCH + 1 + (ps[MATERIAL_BRANCH] & 0xffff) as usize,
            profile.epilogue
        );
        let frame = fixture(profile);
        let lowered = lower(&gs, &ps, &frame, 256).unwrap();
        assert_eq!(lowered.texture_slots, [0, 1, 2]);
        for (offset, [opcode, operands]) in profile.inline_samples {
            assert_eq!(
                lowered.pixel.code[offset..offset + 2],
                [opcode & !1, operands]
            );
        }
        assert_eq!(lowered.geometry.mads, 2);
        ps[MATERIAL_BRANCH] ^= 1;
        assert!(lower(&gs, &ps, &frame, 256).is_err());
    }
}
