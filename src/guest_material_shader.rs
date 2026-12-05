//! Lowering for the captured fullscreen material shaders.

use crate::gfx::MATERIAL_PS_VGPRS;
use crate::guest_mrt_shader::{
    lower_fullscreen_geometry, lower_verified, matches_shader, relayout_fullscreen_pixel,
    validate_vsharp,
};
use crate::isa::rdna2;

pub use crate::guest_mrt_shader::{ActiveInputs, FRAME_BYTES, GS_DWORDS};
pub const PS_DWORDS: usize = 784;
pub const PS_E9EC_DWORDS: usize = 856;
pub const PS_80CF_DWORDS: usize = 892;
pub const TARGET_SIDE: u32 = 256;
pub const MIP_ZERO_TARGET_SIDE: u32 = 2048;

const PS_SHA256: [u8; 32] = [
    0x8a, 0xcd, 0x02, 0x2e, 0xd3, 0x09, 0xe8, 0x2c, 0xcc, 0x8c, 0xdb, 0xd6, 0xbd, 0x97, 0xce, 0x99,
    0xf6, 0x6a, 0x42, 0xc0, 0x6f, 0x46, 0x0f, 0x2d, 0x40, 0x74, 0xbc, 0x35, 0x40, 0xd3, 0xaa, 0x96,
];
const E9EC_SHA256: [u8; 32] = [
    0xf1, 0xca, 0x92, 0x4a, 0x8d, 0x18, 0xfd, 0x94, 0xbe, 0xcb, 0xcb, 0x9a, 0xeb, 0xb0, 0x14, 0xbb,
    0x2f, 0x8f, 0xe4, 0x17, 0x40, 0x4a, 0x7b, 0x4b, 0x72, 0x94, 0xaf, 0xe6, 0x6c, 0x58, 0xeb, 0x49,
];
const PS_80CF_SHA256: [u8; 32] = [
    0xe9, 0x7f, 0xa1, 0x27, 0xcb, 0x20, 0x12, 0xba, 0xe3, 0xa7, 0x65, 0x7c, 0x4b, 0xe9, 0x70, 0x8d,
    0x7f, 0xd3, 0x00, 0x6c, 0xbf, 0xf6, 0x35, 0x36, 0x5a, 0xbc, 0xc9, 0x98, 0xc6, 0x47, 0xea, 0x7f,
];
const MATERIAL_BRANCH: usize = 0x2f;
const EPILOGUE: usize = 0x2fa;
const INLINE_SAMPLE: usize = 0x28;
const PS_VGPR_LIMIT: u32 = 28;
const ACTIVE_PS_VGPRS: u32 = 29;
const TEXTURE_RECORDS: u32 = 131072;
const MATERIAL_RECORD_BYTES: usize = 0x130;
const MAX_MATERIAL_RECORDS: usize = 19;
const SAMPLER_RECORDS: usize = 128;
const SAMPLER_RECORD_BYTES: usize = 16;
const SAMPLE_SITES: [(usize, [u32; 2]); 4] = [
    (INLINE_SAMPLE, [0xf080_0f09, 0x0040_0000]),
    (0xc7, [0xf080_0809, 0x0040_0404]),
    (0x14a, [0xf080_0809, 0x0040_0408]),
    (0x158, [0xf080_0f09, 0x0060_0408]),
];
const SCALAR_SIGN_MOVES: [(usize, [u32; 2], [u32; 3]); 2] = [
    (
        0x10a,
        [0x7e20_02f9, 0x0096_0600],
        [0xd51d_0010, 0x0001_fe00, 0x8000_0000],
    ),
    (
        0x10c,
        [0x7e1e_02f9, 0x0096_0601],
        [0xd51d_000f, 0x0001_fe01, 0x8000_0000],
    ),
];
const MRT2_MATERIAL_BRANCH: usize = 0x36;
const E9EC_EPILOGUE: usize = 0x339;
const E9EC_INLINE_SAMPLES: [(usize, [u32; 2]); 2] = [
    (0x2d, [0xf080_0f09, 0x0002_0004]),
    (0x2f, [0xf080_0f09, 0x0006_0404]),
];
const E9EC_MATERIAL_SAMPLES: [(usize, [u32; 2]); 4] = [
    (0xcd, [0xf080_0809, 0x0040_0908]),  // Lookahead row +0x00, alpha.
    (0x153, [0xf080_0809, 0x0040_080c]), // Current row +0x00, alpha.
    (0x161, [0xf080_0f09, 0x0060_080c]), // Current row +0x00, RGBA.
    (0x31e, [0xf080_0f09, 0x0040_040c]), // Current row +0x20, RGBA.
];
const E9EC_SIGN_MOVES: [(usize, [u32; 2], [u32; 3]); 2] = [
    (
        0x113,
        [0x7e26_02f9, 0x0096_0600],
        [0xd51d_0013, 0x0001_fe00, 0x8000_0000],
    ),
    (
        0x115,
        [0x7e24_02f9, 0x0096_0601],
        [0xd51d_0012, 0x0001_fe01, 0x8000_0000],
    ),
];
const PS_80CF_EPILOGUE: usize = 0x363;
const PS_80CF_INLINE_SAMPLES: [(usize, [u32; 2]); 2] = [
    (0x2d, [0xf080_0f09, 0x0002_0004]),
    (0x2f, [0xf080_0709, 0x0006_0804]),
];
const PS_80CF_MATERIAL_SAMPLES: [(usize, [u32; 2]); 4] = [
    (0xcd, [0xf080_0809, 0x0040_0504]),
    (0x151, [0xf080_0809, 0x0040_040b]),
    (0x15f, [0xf080_0f09, 0x0060_040b]),
    (0x31d, [0xf080_0309, 0x0040_000b]),
];
const PS_80CF_SIGN_MOVES: [(usize, [u32; 2], [u32; 3]); 2] = [
    (0x111, E9EC_SIGN_MOVES[0].1, E9EC_SIGN_MOVES[0].2),
    (0x113, E9EC_SIGN_MOVES[1].1, E9EC_SIGN_MOVES[1].2),
];

#[derive(Clone, Copy)]
enum Secondary {
    None,
    Rgba,
    Normal,
}

pub struct LoweredMaterial {
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
    /// Global 32-byte texture descriptor slot sampled by the shader.
    pub texture_slot: u32,
}

pub struct LoweredActiveMaterial {
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
    /// Global 32-byte texture descriptor slots, sorted and deduplicated.
    pub texture_slots: Vec<u32>,
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn frame_texture(frame: &[u8], side: u32) -> Result<u32, String> {
    if frame.len() != FRAME_BYTES || !matches!(side, TARGET_SIDE | MIP_ZERO_TARGET_SIDE) {
        return Err(
            "fullscreen material shader requires a complete 256- or 2048-square frame".into(),
        );
    }
    if word(frame, 0x10) != side {
        return Err("fullscreen material frame extent differs from the output".into());
    }
    let slot = word(frame, 0x20);
    check_texture_slot(slot)?;
    Ok(slot)
}

fn check_texture_slot(slot: u32) -> Result<(), String> {
    if slot == 0 || slot >= TEXTURE_RECORDS {
        return Err("fullscreen material texture index is outside the verified table".into());
    }
    Ok(())
}

fn validate_frame(frame: &[u8], side: u32) -> Result<u32, String> {
    let slot = frame_texture(frame, side)?;
    let start = word(frame, 0x78);
    let end = word(frame, 0x7c);
    if start != end || end > word(frame, 0) {
        return Err("fullscreen material frame does not skip the verified material loop".into());
    }
    Ok(slot)
}

fn active_slots(inputs: &ActiveInputs<'_>) -> Result<Vec<u32>, String> {
    material_slots(
        inputs,
        vec![frame_texture(inputs.frame, inputs.side)?],
        Secondary::None,
    )
}

fn check_roots(inputs: &ActiveInputs<'_>) -> Result<(), String> {
    if inputs.global.len() != 32 || inputs.srt.len() != 24 {
        return Err("fullscreen material roots have an invalid extent".into());
    }
    validate_vsharp(&inputs.global[16..], 32, TEXTURE_RECORDS as usize)?;
    let frame_address = u64::from_le_bytes(inputs.srt[16..24].try_into().unwrap());
    if frame_address == 0
        || !frame_address.is_multiple_of(4)
        || frame_address > (1 << 48) - FRAME_BYTES as u64
    {
        return Err("fullscreen material SRT has an invalid frame pointer".into());
    }
    Ok(())
}

fn check_material_interval(frame: &[u8]) -> Result<(usize, usize, usize), String> {
    let count = word(frame, 0) as usize;
    let start = word(frame, 0x78) as usize;
    let end = word(frame, 0x7c) as usize;
    if start >= end || end > count || count > MAX_MATERIAL_RECORDS {
        return Err("fullscreen material interval or table extent was not captured".into());
    }
    Ok((start, end, count))
}

fn check_active_material_roots(inputs: &ActiveInputs<'_>, count: usize) -> Result<(), String> {
    check_roots(inputs)?;
    validate_vsharp(&inputs.global[..16], SAMPLER_RECORD_BYTES, SAMPLER_RECORDS)?;
    validate_vsharp(inputs.srt, MATERIAL_RECORD_BYTES, count)
}

fn material_slots(
    inputs: &ActiveInputs<'_>,
    mut slots: Vec<u32>,
    secondary: Secondary,
) -> Result<Vec<u32>, String> {
    let (start, end, count) = check_material_interval(inputs.frame)?;
    if inputs.materials.len() != count * MATERIAL_RECORD_BYTES
        || inputs.samplers.len() != SAMPLER_RECORDS * SAMPLER_RECORD_BYTES
    {
        return Err("fullscreen material interval or table extent was not captured".into());
    }
    check_active_material_roots(inputs, count)?;
    let row = |index: usize| {
        let offset = index * MATERIAL_RECORD_BYTES;
        &inputs.materials[offset..offset + MATERIAL_RECORD_BYTES]
    };
    let mut require_sample = |row: &[u8],
                              texture_offset: usize,
                              sampler_offset: usize|
     -> Result<(), String> {
        let texture = word(row, texture_offset);
        check_texture_slot(texture)?;
        let sampler = word(row, sampler_offset) as usize;
        if sampler >= SAMPLER_RECORDS {
            return Err("fullscreen material sampler index is outside the verified table".into());
        }
        let base = sampler * SAMPLER_RECORD_BYTES;
        let control = [0, 4, 8, 12].map(|offset| word(inputs.samplers, base + offset));
        let clamp = if sampler_offset == 0x5c { 0x12 } else { 0x36 };
        // Primary samples also use wrapping sampler slot zero. Its zero fourth
        // word makes Adjust a no-op and leaves the address mode intact.
        let wrap =
            sampler_offset == 0x58 && sampler == 0 && control == [0, 0x00ff_f000, 0x0a50_0000, 0];
        if control != [clamp, 0x00ff_f000, 0x0a50_0000, 0] && !wrap {
            return Err(
                "fullscreen material selected sampler differs from the captured control".into(),
            );
        }
        slots.push(texture);
        Ok(())
    };
    let mut index = start;
    while index < end {
        let current = row(index);
        let next = index + 1;
        // Lookahead uses the table count, not the end of this draw's interval.
        // Bit 2 consumes the next row even when the lookahead alpha is zero.
        index = if next < count && word(row(next), 0x50) & 4 != 0 {
            let lookahead = row(next);
            if word(lookahead, 0xac) & 0x7fff_ffff != 0 {
                require_sample(lookahead, 0, 0x58)?;
            }
            next + 1
        } else {
            next
        };
        let flags = word(current, 0x50);
        // Bit 20 uses baked color. Bit 25 samples only alpha if a texture is set.
        if flags & (1 << 20) == 0 && (flags & (1 << 25) == 0 || word(current, 0) != 0) {
            require_sample(current, 0, 0x58)?;
        }
        // Each two-target variant has its own packed fallback and secondary texture field.
        match secondary {
            Secondary::Rgba if flags & (1 << 22) == 0 => require_sample(current, 0x20, 0x58)?,
            Secondary::Normal if flags & (1 << 21) == 0 => require_sample(current, 0x10, 0x5c)?,
            _ => {}
        }
    }
    slots.sort_unstable();
    slots.dedup();
    Ok(slots)
}

/// Lowers the shader for the checked empty material interval.
///
/// The caller binds the same frame bytes, two global V#s, the two-entry SRT
/// (material V# and frame pointer), and a verified native texture at the
/// returned slot. The material V# is loaded but not dereferenced on this path.
pub fn lower(gs: &[u32], ps: &[u32], frame: &[u8], side: u32) -> Result<LoweredMaterial, String> {
    if !matches_shader(ps, PS_DWORDS, PS_SHA256) {
        return Err("fullscreen material shader differs from the captured program".into());
    }
    let texture_slot = validate_frame(frame, side)?;
    if ps[MATERIAL_BRANCH] != 0xbf84_0000 | (EPILOGUE - MATERIAL_BRANCH - 1) as u32
        || ps[0x0d..0x0f] != [0xbe8a_04ff, 0x0500_0000]
        || ps[INLINE_SAMPLE..INLINE_SAMPLE + 2] != SAMPLE_SITES[0].1
    {
        return Err(
            "fullscreen material branch or sampler differs from the verified program".into(),
        );
    }
    // On the proven empty interval the branch is always taken. The retained
    // epilogue restores EXEC and keeps its frame-dependent unpremultiply.
    let mut projection = ps[..MATERIAL_BRANCH].to_vec();
    projection.extend_from_slice(&ps[EPILOGUE..]);
    // The inline S# is [0, 0x00fff000, 0x05000000, 0] at this sole sample.
    projection[INLINE_SAMPLE] &= !1;
    let geometry = lower_fullscreen_geometry(gs)?;
    let pixel = rdna2::lower(&projection)?;
    rdna2::verify(&projection, &pixel)?;
    if pixel.vgprs > PS_VGPR_LIMIT
        || pixel.branches != 1
        || pixel.mads != 0
        || pixel.image_sample_adjustments != 0
    {
        return Err("fullscreen material lowering differs from the verified profile".into());
    }
    Ok(LoweredMaterial {
        geometry,
        pixel,
        texture_slot,
    })
}

/// Lowers the full material loop with bounded frame, V#, and sampler reads.
///
/// The caller binds the same data bytes and a native texture for every returned
/// slot, and reserves 32 pixel VGPRs. Pointer relocation, texture provenance,
/// BO bounds and synchronization remain the caller's responsibility.
pub fn lower_active(
    gs: &[u32],
    ps: &[u32],
    inputs: ActiveInputs<'_>,
) -> Result<LoweredActiveMaterial, String> {
    lower_active_program(gs, ps, || active_slots(&inputs))
}

/// Lowers the full material loop using the texture slots resolved on the GPU.
///
/// # Safety
/// Before submitting the lowered programs, the caller must prove on the GPU
/// that all active material row and sampler accesses are valid and that
/// `texture_slots` contains every sampled slot, including the frame texture.
/// The draw must use the same immutable input data as that proof and bind a
/// verified native texture for each returned slot. The caller is responsible
/// for pointer relocation, BO bounds, and synchronization.
pub unsafe fn lower_active_with_gpu_slots(
    gs: &[u32],
    ps: &[u32],
    texture_slots: Vec<u32>,
) -> Result<LoweredActiveMaterial, String> {
    lower_active_program(gs, ps, || {
        // The frame and each consumed row can contribute one distinct slot.
        check_gpu_slots(texture_slots, MAX_MATERIAL_RECORDS + 1)
    })
}

fn check_gpu_slots(mut slots: Vec<u32>, max_count: usize) -> Result<Vec<u32>, String> {
    slots.iter().copied().try_for_each(check_texture_slot)?;
    slots.sort_unstable();
    slots.dedup();
    if slots.is_empty() || slots.len() > max_count {
        return Err("fullscreen material texture slot count is outside the verified bound".into());
    }
    Ok(slots)
}

fn lower_active_program(
    gs: &[u32],
    ps: &[u32],
    slots: impl FnOnce() -> Result<Vec<u32>, String>,
) -> Result<LoweredActiveMaterial, String> {
    if !matches_shader(ps, PS_DWORDS, PS_SHA256) || ps[0x0d..0x0f] != [0xbe8a_04ff, 0x0500_0000] {
        return Err("fullscreen material shader or inline sampler differs from the capture".into());
    }
    let texture_slots = slots()?;
    let (projection, branches) =
        relayout_fullscreen_pixel(ps, SAMPLE_SITES.iter(), &SCALAR_SIGN_MOVES)?;
    let (geometry, pixel) = lower_verified(gs, &projection, ACTIVE_PS_VGPRS)?;
    if pixel.vgprs != ACTIVE_PS_VGPRS || pixel.branches != branches {
        return Err("fullscreen active material shader register or branch layout differs".into());
    }
    Ok(LoweredActiveMaterial {
        geometry,
        pixel,
        texture_slots,
    })
}

/// Lowers the exact two-target fullscreen program for checked frame and materials.
///
/// The caller binds the same snapshots and provides a valid native texture for
/// each returned slot. The material and sampler snapshots may be empty when
/// the frame skips the whole material loop.
pub fn lower_mrt2(
    gs: &[u32],
    ps: &[u32],
    inputs: ActiveInputs<'_>,
) -> Result<LoweredActiveMaterial, String> {
    lower_mrt2_program(gs, ps, inputs, None)
}

/// Lowers the two-target program using GPU-resolved slots for an active interval.
/// An empty interval uses the checked frame slots and retains the fixed projection.
/// The `materials` and `samplers` slices are unused.
///
/// # Safety
/// Before submitting the lowered programs for an active interval, the caller must
/// prove on the GPU that all active material row and sampler accesses are valid
/// and that `texture_slots` contains every sampled slot. The draw must use the
/// same immutable input data as that proof and bind a verified native texture for
/// each returned slot. The caller is responsible for pointer relocation, BO
/// bounds, and synchronization.
pub unsafe fn lower_mrt2_with_gpu_slots(
    gs: &[u32],
    ps: &[u32],
    inputs: ActiveInputs<'_>,
    texture_slots: Vec<u32>,
) -> Result<LoweredActiveMaterial, String> {
    lower_mrt2_program(gs, ps, inputs, Some(texture_slots))
}

fn lower_mrt2_program(
    gs: &[u32],
    ps: &[u32],
    inputs: ActiveInputs<'_>,
    gpu_slots: Option<Vec<u32>>,
) -> Result<LoweredActiveMaterial, String> {
    let (epilogue, secondary_slot, secondary, inline_samples, material_samples, sign_moves) =
        if matches_shader(ps, PS_E9EC_DWORDS, E9EC_SHA256) {
            (
                E9EC_EPILOGUE,
                0x40,
                Secondary::Rgba,
                &E9EC_INLINE_SAMPLES,
                &E9EC_MATERIAL_SAMPLES,
                &E9EC_SIGN_MOVES,
            )
        } else if matches_shader(ps, PS_80CF_DWORDS, PS_80CF_SHA256) {
            (
                PS_80CF_EPILOGUE,
                0x30,
                Secondary::Normal,
                &PS_80CF_INLINE_SAMPLES,
                &PS_80CF_MATERIAL_SAMPLES,
                &PS_80CF_SIGN_MOVES,
            )
        } else {
            return Err("two-target material shader differs from the captured programs".into());
        };
    if ps[0x0f..0x12] != [0x9280_ac8c, 0xbe82_04ff, 0x0500_0000]
        || ps[MRT2_MATERIAL_BRANCH] != 0xbf84_0000 | (epilogue - MRT2_MATERIAL_BRANCH - 1) as u32
    {
        return Err("two-target material shader differs from the captured program".into());
    }
    if inputs.side != TARGET_SIDE {
        return Err("two-target material shader requires the measured 256-square view".into());
    }
    let primary = frame_texture(inputs.frame, inputs.side)?;
    let secondary_texture = word(inputs.frame, secondary_slot);
    check_texture_slot(secondary_texture)?;
    let mut texture_slots = vec![primary, secondary_texture];
    let (start, end, count) = (
        word(inputs.frame, 0x78),
        word(inputs.frame, 0x7c),
        word(inputs.frame, 0),
    );

    let (projection, branches) = if start == end && end <= count {
        check_roots(&inputs)?;
        texture_slots.sort_unstable();
        texture_slots.dedup();
        let mut projection = ps[..MRT2_MATERIAL_BRANCH].to_vec();
        projection.extend_from_slice(&ps[epilogue..]);
        // Both straight-line sites use [0, 0x00fff000, 0x05000000, 0].
        let (code, _) = relayout_fullscreen_pixel(&projection, inline_samples.iter(), &[])?;
        (code, 1)
    } else {
        texture_slots = if let Some(slots) = gpu_slots {
            let (_, _, count) = check_material_interval(inputs.frame)?;
            check_active_material_roots(&inputs, count)?;
            let slots = check_gpu_slots(slots, 2 + 2 * count)?;
            if texture_slots
                .iter()
                .any(|slot| slots.binary_search(slot).is_err())
            {
                return Err("GPU-resolved two-target material slots omit an inline texture".into());
            }
            slots
        } else {
            material_slots(&inputs, texture_slots, secondary)?
        };
        let sites = inline_samples.iter().chain(material_samples.iter());
        relayout_fullscreen_pixel(ps, sites, sign_moves)?
    };
    let (geometry, pixel) = lower_verified(gs, &projection, MATERIAL_PS_VGPRS)?;
    if pixel.branches != branches {
        return Err("two-target material shader branch layout differs from the capture".into());
    }
    Ok(LoweredActiveMaterial {
        geometry,
        pixel,
        texture_slots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{Format, check::program_insts};

    fn set_word(frame: &mut [u8], offset: usize, value: u32) {
        frame[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn write(bytes: &mut [u8], offset: usize, words: &[u32]) {
        for (index, value) in words.iter().copied().enumerate() {
            set_word(bytes, offset + index * 4, value);
        }
    }

    fn frame() -> [u8; FRAME_BYTES] {
        let mut frame = [0; FRAME_BYTES];
        set_word(&mut frame, 0x10, TARGET_SIDE);
        set_word(&mut frame, 0x20, 11);
        frame
    }

    #[test]
    fn empty_interval_proof_bounds_frame_extent_and_texture_slot() {
        let mut frame = frame();
        assert_eq!(validate_frame(&frame, 256).unwrap(), 11);
        assert!(validate_frame(&frame, 512).is_err());
        assert!(validate_frame(&frame[..0x80], 256).is_err());
        set_word(&mut frame, 0x10, 128);
        assert!(validate_frame(&frame, 256).is_err());
        set_word(&mut frame, 0x10, 256);
        set_word(&mut frame, 0x7c, 1);
        assert!(validate_frame(&frame, 256).is_err());
        set_word(&mut frame, 0x78, 1);
        assert!(validate_frame(&frame, 256).is_err());
        set_word(&mut frame, 0, 2);
        assert_eq!(validate_frame(&frame, 256).unwrap(), 11);
        set_word(&mut frame, 0x20, TEXTURE_RECORDS);
        assert!(validate_frame(&frame, 256).is_err());
        set_word(&mut frame, 0x20, 0);
        assert!(validate_frame(&frame, 256).is_err());
    }

    #[test]
    fn active_proof_follows_baked_color_and_cross_interval_lookahead() {
        let mut frame = frame();
        set_word(&mut frame, 0, 3);
        set_word(&mut frame, 0x7c, 2);
        let mut global = [0; 32];
        write(&mut global, 0, &[0x1000, 16 << 16, 128, 0x5204]);
        write(
            &mut global,
            16,
            &[0x2000, 32 << 16, TEXTURE_RECORDS, 0x5204],
        );
        let mut srt = [0; 24];
        write(&mut srt, 0, &[0x3000, 0x130 << 16, 3, 0x5204, 0x4000, 0]);
        let mut materials = [0; MATERIAL_RECORD_BYTES * 3];
        for (row, slot) in materials
            .chunks_exact_mut(MATERIAL_RECORD_BYTES)
            .zip([20, 21, 22])
        {
            set_word(row, 0, slot);
            set_word(row, 0x58, 11);
        }
        let mut samplers = [0; SAMPLER_RECORD_BYTES * SAMPLER_RECORDS];
        write(&mut samplers, 11 * 16, &[0x36, 0x00ff_f000, 0x0a50_0000, 0]);
        let check = |materials: &[u8], samplers: &[u8]| {
            active_slots(&ActiveInputs {
                side: 256,
                frame: &frame,
                global: &global,
                srt: &srt,
                materials,
                samplers,
            })
        };
        assert_eq!(check(&materials, &samplers).unwrap(), [11, 20, 21]);
        set_word(&mut materials, 0x50, 1 << 20);
        assert_eq!(check(&materials, &samplers).unwrap(), [11, 21]);
        set_word(&mut materials, 2 * MATERIAL_RECORD_BYTES + 0x50, 4);
        set_word(
            &mut materials,
            2 * MATERIAL_RECORD_BYTES + 0xac,
            (-0.0f32).to_bits(),
        );
        assert_eq!(check(&materials, &samplers).unwrap(), [11, 21]);
        set_word(
            &mut materials,
            2 * MATERIAL_RECORD_BYTES + 0xac,
            1.0f32.to_bits(),
        );
        assert_eq!(check(&materials, &samplers).unwrap(), [11, 21, 22]);
        set_word(&mut materials, MATERIAL_RECORD_BYTES + 0x50, 4 | (1 << 25));
        set_word(&mut materials, MATERIAL_RECORD_BYTES, 0);
        assert_eq!(check(&materials, &samplers).unwrap(), [11]);
        set_word(
            &mut materials,
            MATERIAL_RECORD_BYTES + 0xac,
            1.0f32.to_bits(),
        );
        assert!(check(&materials, &samplers).is_err());
        set_word(&mut materials, MATERIAL_RECORD_BYTES, 21);
        set_word(&mut samplers, 11 * 16 + 12, 0x1000);
        assert!(check(&materials, &samplers).is_err());
        assert!(check(&materials[..2 * MATERIAL_RECORD_BYTES], &samplers).is_err());
    }

    #[test]
    fn normal_material_uses_its_own_texture_and_sampler() {
        let mut frame = frame();
        set_word(&mut frame, 0, 1);
        set_word(&mut frame, 0x7c, 1);
        let mut global = [0; 32];
        write(&mut global, 0, &[0x1000, 16 << 16, 128, 0x5204]);
        write(
            &mut global,
            16,
            &[0x2000, 32 << 16, TEXTURE_RECORDS, 0x5204],
        );
        let mut srt = [0; 24];
        write(&mut srt, 0, &[0x3000, 0x130 << 16, 1, 0x5204, 0x4000, 0]);
        let mut material = [0; MATERIAL_RECORD_BYTES];
        set_word(&mut material, 0, 20);
        set_word(&mut material, 0x10, 21);
        set_word(&mut material, 0x20, 22);
        write(&mut material, 0x58, &[11, 14]);
        let mut samplers = [0; SAMPLER_RECORD_BYTES * SAMPLER_RECORDS];
        write(&mut samplers, 11 * 16, &[0x36, 0x00ff_f000, 0x0a50_0000, 0]);
        write(&mut samplers, 14 * 16, &[0x12, 0x00ff_f000, 0x0a50_0000, 0]);
        let check = |materials: &[u8], samplers: &[u8]| {
            let inputs = ActiveInputs {
                side: TARGET_SIDE,
                frame: &frame,
                global: &global,
                srt: &srt,
                materials,
                samplers,
            };
            material_slots(&inputs, vec![11, 18], Secondary::Normal)
        };
        assert_eq!(check(&material, &samplers).unwrap(), [11, 18, 20, 21]);
        set_word(&mut samplers, 14 * 16 + 12, 1);
        assert!(check(&material, &samplers).is_err());
        set_word(&mut material, 0x50, 1 << 21);
        assert_eq!(check(&material, &samplers).unwrap(), [11, 18, 20]);
    }

    #[test]
    #[ignore = "requires the private captured two-target shader binaries"]
    fn captured_mrt2_lowers_both_intervals_with_authored_resources() {
        let path = std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_MRT2_CAPTURE").unwrap());
        let read_words = |name| {
            std::fs::read(path.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_words("GS_12a47bd513e9932f.bin");
        let ps = read_words("PS_e9eca31c7d4b0b86.bin");
        let mut frame = frame();
        set_word(&mut frame, 0x40, 9);
        let mut global = [0; 32];
        write(&mut global, 0, &[0x1000, 16 << 16, 128, 0x5204]);
        write(
            &mut global,
            16,
            &[0x2000, 32 << 16, TEXTURE_RECORDS, 0x5204],
        );
        let mut srt = [0; 24];
        write(&mut srt, 0, &[0x3000, 0x130 << 16, 3, 0x5204, 0x4000, 0]);
        let check = |frame: &[u8], materials: &[u8], samplers: &[u8]| {
            lower_mrt2(
                &gs,
                &ps,
                ActiveInputs {
                    side: TARGET_SIDE,
                    frame,
                    global: &global,
                    srt: &srt,
                    materials,
                    samplers,
                },
            )
        };
        let lower_with_gpu = |frame: &[u8], global: &[u8], slots| {
            // Compare lowering only. This test never submits the programs.
            unsafe {
                lower_mrt2_with_gpu_slots(
                    &gs,
                    &ps,
                    ActiveInputs {
                        side: TARGET_SIDE,
                        frame,
                        global,
                        srt: &srt,
                        materials: &[],
                        samplers: &[],
                    },
                    slots,
                )
            }
        };
        let empty = check(&frame, &[], &[]).unwrap();
        assert_eq!(empty.texture_slots, [9, 11]);
        let gpu_empty = lower_with_gpu(&frame, &global, vec![]).unwrap();
        assert_eq!(gpu_empty.texture_slots, empty.texture_slots);
        assert_eq!(gpu_empty.pixel.code, empty.pixel.code);
        assert_eq!(empty.pixel.mads, 0);
        assert_eq!(empty.pixel.branches, 1);
        assert!(empty.pixel.vgprs <= MATERIAL_PS_VGPRS);
        set_word(&mut frame, 0, 3);
        set_word(&mut frame, 0x7c, 2);
        let mut materials = [0; MATERIAL_RECORD_BYTES * 3];
        for (row, slot) in materials
            .chunks_exact_mut(MATERIAL_RECORD_BYTES)
            .zip(20..23)
        {
            set_word(row, 0, slot);
            set_word(row, 0x20, slot + 10);
            set_word(row, 0x58, 11);
        }
        set_word(&mut materials, MATERIAL_RECORD_BYTES + 0x50, 1 << 20);
        set_word(&mut materials, 2 * MATERIAL_RECORD_BYTES + 0x50, 4);
        set_word(
            &mut materials,
            2 * MATERIAL_RECORD_BYTES + 0xac,
            0.25f32.to_bits(),
        );
        let mut samplers = [0; SAMPLER_RECORD_BYTES * SAMPLER_RECORDS];
        write(&mut samplers, 11 * 16, &[0x36, 0x00ff_f000, 0x0a50_0000, 0]);
        let active = check(&frame, &materials, &samplers).unwrap();
        assert_eq!(active.texture_slots, [9, 11, 20, 22, 30, 31]);
        let gpu_active = lower_with_gpu(&frame, &global, vec![31, 9, 20, 30, 11, 22, 31]).unwrap();
        assert_eq!(gpu_active.texture_slots, active.texture_slots);
        assert_eq!(gpu_active.geometry.code, active.geometry.code);
        assert_eq!(gpu_active.pixel.code, active.pixel.code);
        assert!(lower_with_gpu(&frame, &global, vec![11, 20, 22, 30, 31]).is_err());
        assert!(lower_with_gpu(&frame, &global, vec![9, 11, TEXTURE_RECORDS]).is_err());
        assert!(lower_with_gpu(&frame, &global, (9..=17).collect()).is_err());
        let mut bad_global = global;
        set_word(&mut bad_global, 8, 127);
        assert!(lower_with_gpu(&frame, &bad_global, active.texture_slots.clone()).is_err());
        set_word(
            &mut materials,
            MATERIAL_RECORD_BYTES + 0x50,
            (1 << 20) | (1 << 22),
        );
        assert_eq!(
            check(&frame, &materials, &samplers).unwrap().texture_slots,
            [9, 11, 20, 22, 30]
        );
        set_word(&mut samplers, 11 * 16 + 12, 1);
        assert!(check(&frame, &materials, &samplers).is_err());
        assert!(check(&frame, &materials[..MATERIAL_RECORD_BYTES * 2], &samplers).is_err());

        for (pixel, sample_count, stats) in [
            (empty.pixel, 2, (18, 0, 1)),
            (active.pixel, 6, (29, 96, 35)),
        ] {
            let (instructions, complete) = program_insts(&pixel.code);
            assert!(complete);
            assert_eq!(
                instructions
                    .iter()
                    .filter(|(_, i)| i.format == Format::Mimg && i.op == 0x20)
                    .count(),
                sample_count,
            );
            let exports = instructions
                .iter()
                .filter(|(_, i)| i.format == Format::Exp)
                .map(|(_, i)| (i.w[0] >> 4) & 0x3f)
                .collect::<Vec<_>>();
            assert_eq!(exports, [0, 1]);
            assert_eq!((pixel.vgprs, pixel.mads, pixel.branches), stats);
        }
    }

    #[test]
    #[ignore = "requires the live two-target shader and lookahead resource capture"]
    fn captured_mrt2_lookahead_keeps_the_wrapping_sampler() {
        let path = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_MRT2_LOOKAHEAD_CAPTURE").unwrap(),
        );
        let read = |name| std::fs::read(path.join(name)).unwrap();
        let read_words = |name| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_words("GS_12a47bd513e9932f.bin");
        let ps = read_words("PS_e9eca31c7d4b0b86.bin");
        let frame = read("mrt-frame.bin");
        let global = read("mrt-global-vsharp.bin");
        let srt = read("mrt-ps-srt.bin");
        let mut materials = read("mrt-material-before.storage.bin");
        let mut samplers = read("mrt-global-samplers-before.storage.bin");
        assert_eq!(word(&materials, MATERIAL_RECORD_BYTES + 0x58), 0);
        assert_eq!(word(&materials, MATERIAL_RECORD_BYTES + 0x50), 0x1c);
        let check = |materials: &[u8], samplers: &[u8]| {
            lower_mrt2(
                &gs,
                &ps,
                ActiveInputs {
                    side: TARGET_SIDE,
                    frame: &frame[..FRAME_BYTES],
                    global: &global,
                    srt: &srt,
                    materials,
                    samplers,
                },
            )
        };
        assert_eq!(
            check(&materials, &samplers).unwrap().texture_slots,
            [9, 11, 19702, 19703]
        );
        set_word(&mut samplers, 12, 1);
        assert!(check(&materials, &samplers).is_err());
        set_word(&mut samplers, 12, 0);
        set_word(&mut materials, MATERIAL_RECORD_BYTES + 0xac, 0);
        assert_eq!(
            check(&materials, &samplers).unwrap().texture_slots,
            [9, 11, 19703]
        );
    }

    #[test]
    #[ignore = "requires the private captured singleton shader pair"]
    fn captured_shaders_preserve_the_sample_and_single_export() {
        let path =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_MATERIAL_CAPTURE").unwrap());
        let read_words = |name| {
            std::fs::read(path.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_words("GS_12a47bd513e9932f.bin");
        let mut ps = read_words("PS_986a47322255ea14.bin");
        let frame = frame();
        let result = lower(&gs, &ps, &frame, 256).unwrap();
        assert_eq!(result.texture_slot, 11);
        assert_eq!(result.geometry.mads, 2);
        assert_eq!(
            result.pixel.code[INLINE_SAMPLE..INLINE_SAMPLE + 2],
            [0xf080_0f08, 0x0040_0000]
        );
        let (instructions, complete) = program_insts(&result.pixel.code);
        assert!(complete);
        assert_eq!(
            instructions
                .iter()
                .filter(|(_, i)| i.format == Format::Mimg && i.op == 0x20)
                .count(),
            1
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|(_, i)| i.format == Format::Exp)
                .count(),
            1
        );
        ps[MATERIAL_BRANCH] ^= 1;
        assert!(lower(&gs, &ps, &frame, 256).is_err());
    }

    #[test]
    #[ignore = "requires the private captured active singleton shader and tables"]
    fn first_active_capture_selects_the_two_live_textures() {
        let path =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_MATERIAL_CAPTURE").unwrap());
        let read = |name| std::fs::read(path.join(name)).unwrap();
        let read_words = |name| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_words("GS_12a47bd513e9932f.bin");
        let ps = read_words("PS_986a47322255ea14.bin");
        let result = lower_active(
            &gs,
            &ps,
            ActiveInputs {
                side: TARGET_SIDE,
                frame: &read("mrt-frame.bin")[..FRAME_BYTES],
                global: &read("mrt-global-vsharp.bin"),
                srt: &read("mrt-ps-srt.bin"),
                materials: &read("mrt-material-before.storage.bin"),
                samplers: &read("mrt-global-samplers-before.storage.bin"),
            },
        )
        .unwrap();
        assert_eq!(result.texture_slots, [4881, 28071]);
        // Compare lowering only. This test never submits the programs.
        let gpu =
            unsafe { lower_active_with_gpu_slots(&gs, &ps, vec![28071, 4881, 28071]) }.unwrap();
        assert_eq!(gpu.texture_slots, result.texture_slots);
        assert_eq!(gpu.geometry.code, result.geometry.code);
        assert_eq!(gpu.pixel.code, result.pixel.code);
        for slots in [vec![], vec![0], vec![TEXTURE_RECORDS], (1..=21).collect()] {
            assert!(unsafe { lower_active_with_gpu_slots(&gs, &ps, slots) }.is_err());
        }
        let mut bad_gs = gs.clone();
        bad_gs[0] ^= 1;
        let mut bad_ps = ps.clone();
        bad_ps[0] ^= 1;
        for (geometry, pixel) in [(&bad_gs, &ps), (&gs, &bad_ps)] {
            assert!(unsafe { lower_active_with_gpu_slots(geometry, pixel, vec![4881]) }.is_err());
        }
        assert_eq!(result.pixel.vgprs, 29);
        assert_eq!(result.pixel.mads, 93);
        let (instructions, complete) = program_insts(&result.pixel.code);
        assert!(complete);
        assert_eq!(
            instructions
                .iter()
                .filter(|(_, i)| i.format == Format::Mimg && i.op == 0x20)
                .count(),
            4
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|(_, i)| i.format == Format::Exp)
                .count(),
            1
        );
    }
}
