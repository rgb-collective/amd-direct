//! Exact sampled-alpha shader pairs used by the observed setup overlay.

use crate::{
    amdgpu::{DOMAIN_GTT, Device},
    gfx::graphics_ring,
    guest_mrt_shader::{matches_shader, validate_vsharp},
    guest_texture::{NativeTexture, TSharp},
    isa::rdna2,
    tile,
};
use std::ops::Range;

pub const EXTENT: [u32; 2] = [3840, 2160];
pub const ORDERED_ALPHA_BYTES: usize = EXTENT[0] as usize * EXTENT[1] as usize;
pub const STATIC_ALPHA_BYTES: usize = 2048 * 2048;
pub const MAX_INDICES: u32 = 8192;
pub const SAMPLER_INDEX: u32 = 5;
pub const SAMPLER: [u32; 4] = [0x92, 0x00ff_f000, 0x0a50_0000, 0];

const DUAL_GS: [u8; 32] = [
    0x5a, 0x92, 0xa7, 0x99, 0x88, 0x13, 0x3e, 0x8e, 0xf7, 0x36, 0x58, 0xef, 0xf0, 0xc3, 0xbd, 0x05,
    0x0a, 0x33, 0x47, 0xd6, 0xad, 0x69, 0x23, 0x3e, 0xaa, 0x49, 0x66, 0xe8, 0xa5, 0xc7, 0x5e, 0xdb,
];
const DUAL_PS: [u8; 32] = [
    0x45, 0x4a, 0xe8, 0xf9, 0xa6, 0xa9, 0xff, 0xf2, 0x9e, 0x78, 0x06, 0xec, 0xc6, 0xac, 0x11, 0xde,
    0x30, 0x41, 0x02, 0x9c, 0xe4, 0x80, 0x77, 0x92, 0x18, 0xfe, 0x8c, 0x92, 0x72, 0x32, 0xad, 0xfc,
];
const TABLE_GS: [u8; 32] = [
    0xdc, 0xf4, 0xa8, 0x42, 0x21, 0xb3, 0x26, 0xb9, 0x75, 0x8c, 0xdb, 0x06, 0x2f, 0xcf, 0x15, 0x78,
    0xb6, 0xf5, 0x17, 0x1f, 0x78, 0x0e, 0xbc, 0x0f, 0x69, 0xd6, 0x97, 0xd2, 0x4b, 0x72, 0xc5, 0xdc,
];
const TABLE_PS: [u8; 32] = [
    0x3e, 0x1e, 0x39, 0x99, 0x48, 0x9b, 0xdc, 0xb2, 0x71, 0x9b, 0x77, 0xb3, 0x7d, 0x6b, 0x0f, 0x88,
    0x94, 0x46, 0xc1, 0xa4, 0xce, 0x50, 0xf9, 0x19, 0xf3, 0x03, 0xfb, 0xc0, 0xdf, 0x0b, 0xb0, 0x55,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    DualAlpha,
    TableAlpha,
}

impl Profile {
    pub const fn parameter_count(self) -> usize {
        match self {
            Self::DualAlpha => 2,
            Self::TableAlpha => 5,
        }
    }

    pub const fn native_vgprs(self) -> [u32; 2] {
        match self {
            Self::DualAlpha => [16, 8],
            Self::TableAlpha => [32, 20],
        }
    }

    pub const fn srt_bytes(self) -> usize {
        match self {
            Self::DualAlpha => 72,
            Self::TableAlpha => 40,
        }
    }

    pub const fn constant_bytes(self) -> usize {
        match self {
            Self::DualAlpha => 96,
            // Six float4 rows are selected with trunc(1530.0599 * z + k + 0.1).
            // Z is RGBA8_UNORM, so the greatest reachable row is 1535.
            Self::TableAlpha => 1536 * 16,
        }
    }

    pub const fn vertex_metadata(self) -> [u32; 3] {
        match self {
            Self::DualAlpha => [0x1c60, 0x12020, 0x32020],
            Self::TableAlpha => [0x1c60, 0x11c60, 0x22020],
        }
    }

    pub const fn guest_resources(self) -> [u32; 4] {
        match self {
            Self::DualAlpha => [0x622c_01c2, 0x0003_0010, 0x022c_0101, 0x0a],
            Self::TableAlpha => [0x622c_0087, 0x0003_0010, 0x022c_0083, 0x0a],
        }
    }
}

pub fn identify(gs: &[u32], ps: &[u32]) -> Result<Profile, String> {
    if matches_shader(gs, 152, DUAL_GS) && matches_shader(ps, 44, DUAL_PS) {
        return Ok(Profile::DualAlpha);
    }
    if matches_shader(gs, 192, TABLE_GS) && matches_shader(ps, 68, TABLE_PS) {
        return Ok(Profile::TableAlpha);
    }
    Err("navigation shader pair differs from the capture".into())
}

pub struct LoweredNavigation {
    pub profile: Profile,
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
}

/// Both Adjust sites in the dual-alpha program and the single table-alpha site use
/// the same selected S#. Bind that exact S# after normalizing these instructions.
pub fn lower(gs: &[u32], ps: &[u32], sampler: [u32; 4]) -> Result<LoweredNavigation, String> {
    let profile = identify(gs, ps)?;
    if sampler != SAMPLER {
        return Err("navigation S# differs from the measured zero-adjust sampler".into());
    }
    let samples: &[(usize, u32)] = match profile {
        Profile::DualAlpha => &[(0x60, 0x0087_0404), (0x6c, 0x0085_0202)],
        Profile::TableAlpha => &[(0x60, 0x0043_0502)],
    };
    let mut normalized = ps.to_vec();
    for &(offset, operands) in samples {
        let site = &mut normalized[offset / 4..offset / 4 + 2];
        if site != [0xf080_0809, operands] {
            return Err("navigation shader sample form differs from the capture".into());
        }
        site[0] &= !1;
    }
    let geometry = rdna2::lower(gs)?;
    rdna2::verify(gs, &geometry)?;
    let pixel = rdna2::lower(&normalized)?;
    rdna2::verify(&normalized, &pixel)?;
    let [gs_capacity, ps_capacity] = profile.native_vgprs();
    if geometry.vgprs > gs_capacity || pixel.vgprs > ps_capacity {
        return Err("navigation lowering exceeds the checked wave64 allocations".into());
    }
    Ok(LoweredNavigation {
        profile,
        geometry,
        pixel,
    })
}

pub struct Roots {
    pub constants: Range<u64>,
    pub sampler: Range<u64>,
    pub static_alpha: Option<TSharp>,
    pub ordered_alpha: TSharp,
}

fn checked_range(base: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes as u64).filter(|&end| end <= 1 << 48);
    match end {
        Some(end) if base >= 4096 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err("invalid navigation guest resource address".into()),
    }
}

fn qword(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn tsharp(bytes: &[u8]) -> TSharp {
    TSharp(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    }))
}

fn check_view(view: &TSharp, ordered: bool) -> Result<(), String> {
    let expected = if ordered {
        [0x021b_c3bf, 0x91b0_0800, 0, 0x0070_0000, 0, 0]
    } else {
        [0x01ff_c1ff, 0x9000_0800, 0, 0x0070_0000, 0, 0]
    };
    if (view.0[1] & !0xff) != 0xc010_0000 || view.0[2..] != expected {
        return Err("navigation alpha T# differs from its measured R8_UNORM view".into());
    }
    let (bytes, align) = if ordered {
        (8_847_360, 65536)
    } else {
        (STATIC_ALPHA_BYTES, 256)
    };
    checked_range(view.base_field(), bytes, align).map(|_| ())
}

/// All addresses and original alpha views loaded from the two captured scalar roots.
pub fn describe_roots(
    profile: Profile,
    srt: &[u8],
    global: &[u8],
    sampler_index: u32,
) -> Result<Roots, String> {
    if srt.len() != profile.srt_bytes() || global.len() != 16 || sampler_index != SAMPLER_INDEX {
        return Err("navigation shader roots or sampler selector differ from the capture".into());
    }
    validate_vsharp(global, 16, 128)?;
    let table = qword(global) & ((1 << 48) - 1);
    let sampler = checked_range(table + u64::from(SAMPLER_INDEX) * 16, 16, 16)?;
    let static_alpha = if profile == Profile::DualAlpha {
        let view = tsharp(&srt[8..40]);
        check_view(&view, false)?;
        Some(view)
    } else {
        None
    };
    let ordered_alpha = tsharp(&srt[srt.len() - 32..]);
    check_view(&ordered_alpha, true)?;
    Ok(Roots {
        constants: checked_range(qword(srt), profile.constant_bytes(), 16)?,
        sampler,
        static_alpha,
        ordered_alpha,
    })
}

/// Bind the capture's raw static plane or the complete tight plane resolved by
/// the earlier ordered A8 draw. Both native images are sampled as alpha.
pub fn bind_alpha<'d>(
    device: &'d Device,
    view: &TSharp,
    ordered: bool,
    guest_address: u64,
    bytes: &[u8],
) -> Result<NativeTexture<'d>, String> {
    let (extent, expected_bytes) = if ordered {
        (EXTENT, ORDERED_ALPHA_BYTES)
    } else {
        ([2048, 2048], STATIC_ALPHA_BYTES)
    };
    check_view(view, ordered)?;
    if view.base_field() != guest_address || bytes.len() != expected_bytes {
        return Err("navigation alpha source is not the complete captured view".into());
    }
    let format = tile::format(1).ok_or("R8_UNORM tile format is unavailable")?;
    let [width, height] = extent;
    let layout = tile::Layout::new(&tile::Surface::new_2d(
        tile::LINEAR,
        format,
        width,
        height,
        1,
        1,
    ))?;
    if layout.mips[0].pitch != width || layout.total_size != expected_bytes as u64 {
        return Err("native alpha texture is not tightly packed".into());
    }
    graphics_ring(device)?;
    let mut buffer = device.alloc(layout.total_size, DOMAIN_GTT)?;
    checked_range(buffer.va, bytes.len(), u64::from(layout.base_align))?;
    buffer.try_bytes()?[..bytes.len()].copy_from_slice(bytes);
    let mut descriptor = view.retargeted(buffer.va, tile::LINEAR).0;
    descriptor[2] |= 1 << 31; // Resource level for a GFX10.3 2D sampler.
    descriptor[5] = 4 << 20;
    Ok(NativeTexture { buffer, descriptor })
}
