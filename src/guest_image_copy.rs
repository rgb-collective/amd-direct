//! Native copy of the measured RGBA8_UINT and R32_FLOAT views. The caller
//! resolves ordered DCC color and owns guest publication. The GPU receives only
//! the checked source texels, two private image allocations, and the verified shader.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::{gfx, guest_buffer_dispatch, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const THREADS: [u32; 3] = [8, 8, 1];
pub const DIMENSIONS: [u32; 3] = [2048, 2048, 1];
pub const INITIATOR: u32 = 0x61;
pub const RSRC1: u32 = 0x402c_00c1;
pub const RSRC2: u32 = 0x990;
pub const RSRC3: u32 = 0;
pub const SHADER_BYTES: usize = 80;
pub const SRT_BYTES: usize = 64;

const SHADER_SHA256: [u8; 32] = [
    0x95, 0x9a, 0xee, 0x6d, 0x63, 0xd4, 0xf7, 0xbc, 0x31, 0x13, 0x7e, 0xd5, 0x7d, 0x56, 0x72, 0x22,
    0xaa, 0x92, 0xcb, 0x5d, 0x01, 0x81, 0x53, 0xbd, 0x1c, 0xc0, 0x13, 0x69, 0x6c, 0x5e, 0x03, 0x54,
];
const R32_SHADER_SHA256: [u8; 32] = [
    0xc2, 0x5e, 0x3b, 0x79, 0x70, 0x2c, 0x19, 0x4a, 0x9d, 0x91, 0x5d, 0x7a, 0x04, 0xdd, 0xfb, 0xcf,
    0x3d, 0x61, 0x4d, 0x02, 0x4e, 0xe5, 0x60, 0xaf, 0x3d, 0xe1, 0xaf, 0xc7, 0x25, 0xf2, 0xb5, 0x2d,
];
const R32_DIMENSIONS: [u32; 3] = [64, 320, 1];
const RECT_DIMENSIONS: [u32; 3] = [2560, 1440, 1];
const RGBA8_UINT: u32 = 60;
const RGBA_SELECTORS: u32 = 0xfac;
const R32_FLOAT: u32 = 20;
const R32_SELECTORS: u32 = 0x204;
const MIP_COUNT: u32 = 12;
const GUEST_COLOR_BYTES: u64 = 0x156_0000;
const GUEST_DCC_BYTES: u64 = 0x1_8000;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 64 * 1024;
const GUARD_WORD: u32 = 0x7983_b51a;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
struct CopyProfile {
    level: usize,
    extent: [u32; 2],
    storage_height: u32,
    data_offset: u64,
    dcc_offset: u64,
    dcc_bytes: u64,
}

impl CopyProfile {
    fn stored_bytes(self) -> u64 {
        u64::from(self.extent[0]) * u64::from(self.storage_height) * 4
    }
}

const MIP_ZERO: CopyProfile = CopyProfile {
    level: 0,
    extent: [DIMENSIONS[0]; 2],
    storage_height: DIMENSIONS[1],
    data_offset: 0x56_0000,
    dcc_offset: 0x8000,
    dcc_bytes: 0x1_0000,
};
const MIP_THREE: CopyProfile = CopyProfile {
    level: 3,
    extent: [256; 2],
    storage_height: 256,
    data_offset: 0x2_0000,
    dcc_offset: 0x2000,
    dcc_bytes: 0x1000,
};
const RECT_ZERO: CopyProfile = CopyProfile {
    level: 0,
    extent: [RECT_DIMENSIONS[0], RECT_DIMENSIONS[1]],
    storage_height: 1536,
    data_offset: 0,
    dcc_offset: 0,
    dcc_bytes: 0xf000,
};

#[derive(Clone, Copy)]
enum GuestCopy {
    Tiled(CopyProfile),
    Linear { height: u32 },
    LinearR32,
}

impl GuestCopy {
    fn extent(self) -> [u32; 2] {
        match self {
            Self::Tiled(profile) => profile.extent,
            Self::Linear { height } => [64, height],
            Self::LinearR32 => [R32_DIMENSIONS[0], R32_DIMENSIONS[1]],
        }
    }

    fn pixel_bytes(self) -> usize {
        let [width, height] = self.extent();
        width as usize * height as usize * size_of::<u32>()
    }

    fn format(self) -> (u32, u32) {
        match self {
            Self::LinearR32 => (R32_FLOAT, R32_SELECTORS),
            _ => (RGBA8_UINT, RGBA_SELECTORS),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Guest thread dimensions under initiator 0x61.
    pub dimensions: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    /// SRT address, destination XY, source XY, destination mip, and source mip.
    pub user_data: [u32; 8],
}

#[derive(Debug, PartialEq, Eq)]
pub struct View {
    pub allocation: Range<u64>,
    pub mip: Range<u64>,
    pub metadata: Range<u64>,
    pub mip_metadata: Range<u64>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub source: View,
    pub destination: View,
    pub pixel_bytes: usize,
}

pub struct Output {
    pub destination: View,
    /// Tightly packed, bit-exact storage bytes in the validated image format.
    pub rgba8: Vec<u8>,
}

fn range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address.checked_add(bytes).filter(|&end| end <= VA_LIMIT);
    match end {
        Some(end) if address != 0 && address.is_multiple_of(alignment) => Ok(address..end),
        _ => Err(format!(
            "image copy address {address:#x}+{bytes:#x} is invalid"
        )),
    }
}

fn tiled_view(words: [u32; 8], profile: CopyProfile) -> Result<View, String> {
    let texture = TSharp(words);
    let (descriptor, levels, allocation_bytes, metadata_bytes) =
        if profile.extent == RECT_ZERO.extent {
            (
                [0x0167_c27f, 0x91b0_0fac, 0, 0x0070_0000],
                1,
                0xf0_0000,
                0xf000,
            )
        } else {
            (
                [0x01ff_c1ff, 0x91bb_0fac, 0, 0x0070_00b0],
                MIP_COUNT,
                GUEST_COLOR_BYTES,
                GUEST_DCC_BYTES,
            )
        };
    if words[1] & !0xff != 0xc3c0_0000
        || words[2..6] != descriptor
        || words[6] & 0xff_ffff != 0x6b_0000
        || words[7] == 0
    {
        return Err("image copy requires the measured RGBA8_UINT R_X DCC view".into());
    }
    let allocation = range(texture.base_field(), allocation_bytes, GUARD_BYTES as u64)?;
    let metadata = range(
        u64::from(words[7]) << 16 | u64::from(words[6] >> 24) << 8,
        metadata_bytes,
        4096,
    )?;
    let format = tile::format(RGBA8_UINT).ok_or("missing RGBA8_UINT tile format")?;
    let surface = texture.surface(format, levels, 1)?;
    let layout = tile::Layout::new(&surface)?;
    let level = &layout.mips[profile.level];
    if layout.total_size != allocation_bytes
        || level.in_tail
        || [level.width, level.height] != profile.extent
        || level.offset != profile.data_offset
        || level.size != profile.stored_bytes()
    {
        return Err("image copy guest layout differs from the measured mip values".into());
    }
    let data_start = allocation.start + level.offset;
    let dcc_start = metadata.start + profile.dcc_offset;
    Ok(View {
        allocation,
        mip: data_start..data_start + level.size,
        metadata,
        mip_metadata: dcc_start..dcc_start + profile.dcc_bytes,
    })
}

fn linear_view(words: [u32; 8], profile: GuestCopy) -> Result<View, String> {
    const WIDTH: u32 = 64;
    const PITCH: u32 = WIDTH * 4;
    let [_, height] = profile.extent();
    let (format, selectors) = profile.format();
    if words[1] & !0xff != 0xc000_0000 | format << 20
        || words[2..]
            != [
                (height - 1) << 14 | 0xf,
                0x9000_0000 | selectors,
                0,
                0x0070_0000,
                0,
                0,
            ]
    {
        return Err("image copy requires the measured linear format and view".into());
    }
    let texture = TSharp(words);
    let bytes = u64::from(PITCH * height);
    let format = tile::format(format).ok_or("missing linear image copy tile format")?;
    let layout = tile::Layout::new(&texture.surface(format, 1, 1)?)?;
    let mip = &layout.mips[0];
    if mip.offset != 0
        || mip.pitch != WIDTH
        || mip.rows_padded != height
        || layout.total_size != bytes
    {
        return Err("image copy linear layout differs from the measured row pitch".into());
    }
    let allocation = range(texture.base_field(), bytes, u64::from(PITCH))?;
    Ok(View {
        mip: allocation.clone(),
        allocation,
        metadata: 0..0,
        mip_metadata: 0..0,
    })
}

fn view(bytes: &[u8], profile: GuestCopy) -> Result<View, String> {
    let words =
        std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap()));
    match profile {
        GuestCopy::Tiled(profile) => tiled_view(words, profile),
        GuestCopy::Linear { .. } | GuestCopy::LinearR32 => linear_view(words, profile),
    }
}

fn plan(request: &Request, srt: GuestSpan<'_>) -> Result<(GuestCopy, Views), String> {
    let profile = match (
        request.dimensions,
        request.user_data[6],
        request.user_data[7],
    ) {
        (DIMENSIONS, 0, 0) => GuestCopy::Tiled(MIP_ZERO),
        ([256, 256, 1], 3, 3) => GuestCopy::Tiled(MIP_THREE),
        (RECT_DIMENSIONS, 0, 0) => GuestCopy::Tiled(RECT_ZERO),
        ([64, height @ (128 | 150), 1], 0, 0) => GuestCopy::Linear { height },
        (R32_DIMENSIONS, 0, 0) => GuestCopy::LinearR32,
        _ => {
            return Err(
                "image copy requires a measured full mip extent and matching levels".into(),
            );
        }
    };
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
        || request.user_data[2..6] != [0; 4]
    {
        return Err("image copy requires a full zero-offset launch for the selected mip".into());
    }
    let srt_address = u64::from(request.user_data[0]) | u64::from(request.user_data[1]) << 32;
    if srt.access != Access::ReadOnly || srt.guest_va != srt_address || srt.bytes.len() != SRT_BYTES
    {
        return Err("image copy requires the exact read-only SRT snapshot".into());
    }
    let root = range(srt_address, SRT_BYTES as u64, 8)?;
    let destination = view(&srt.bytes[..SRT_BYTES / 2], profile)?;
    let source = view(&srt.bytes[SRT_BYTES / 2..], profile)?;
    let ranges = [
        &root,
        &source.allocation,
        &source.metadata,
        &destination.allocation,
        &destination.metadata,
    ];
    for (i, lhs) in ranges.iter().enumerate() {
        if ranges[i + 1..]
            .iter()
            .any(|rhs| lhs.start < rhs.end && rhs.start < lhs.end)
        {
            return Err("image copy SRT, data, and DCC allocations overlap".into());
        }
    }
    Ok((
        profile,
        Views {
            source,
            destination,
            pixel_bytes: profile.pixel_bytes(),
        },
    ))
}

pub(super) fn validate_shader(shader: &[u8]) -> Result<(), String> {
    check_shader_digest(shader, SHADER_SHA256)
}

fn check_shader_digest(shader: &[u8], digest: [u8; 32]) -> Result<(), String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != digest {
        return Err("image copy shader differs from the measured capture".into());
    }
    Ok(())
}

fn checked_plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
) -> Result<(GuestCopy, Views), String> {
    if request.dimensions == R32_DIMENSIONS {
        check_shader_digest(shader, R32_SHADER_SHA256)?;
    } else {
        validate_shader(shader)?;
    }
    plan(request, srt)
}

/// Validates the exact program and guest layout without accessing a GPU.
pub fn validate(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Views, String> {
    let (_, views) = checked_plan(request, shader, srt)?;
    Ok(views)
}

fn native_allocation_bytes(layout: &tile::Layout) -> usize {
    layout.total_size as usize + 2 * GUARD_BYTES
}

fn native_descriptor(
    allocation_base: u64,
    layout: &tile::Layout,
    profile: GuestCopy,
) -> Result<[u32; 8], String> {
    range(
        allocation_base,
        native_allocation_bytes(layout) as u64,
        GUARD_BYTES as u64,
    )?;
    let base = allocation_base + GUARD_BYTES as u64;
    let x = layout.surface.width - 1;
    let y = layout.surface.height - 1;
    let (format, selectors) = profile.format();
    Ok([
        (base >> 8) as u32,
        (base >> 40) as u32 | format << 20 | (x & 3) << 30,
        1 << 31 | y << 14 | x >> 2,
        9 << 28 | layout.surface.mode << 20 | selectors,
        0,
        4 << 20,
        0,
        0,
    ])
}

fn native_layout(profile: GuestCopy) -> Result<tile::Layout, String> {
    let (mode, [width, height]) = match profile {
        GuestCopy::Tiled(copy) => (tile::S_64KB, [copy.extent[0], copy.storage_height]),
        // The private 256-square allocation contains the two extra Y lanes
        // in the non-multiple-of-eight 150-row launch.
        GuestCopy::Linear { .. } => (tile::S_64KB, MIP_THREE.extent),
        GuestCopy::LinearR32 => (tile::LINEAR, profile.extent()),
    };
    let format = tile::format(profile.format().0).ok_or("missing native image copy format")?;
    let surface = tile::Surface::new_2d(mode, format, width, height, 1, 1);
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != u64::from(width * height * format.bytes) || layout.mips[0].in_tail {
        return Err("image copy native layout is not the expected one-level surface".into());
    }
    Ok(layout)
}

fn pixel_word(layout: &tile::Layout, x: u32, y: u32) -> usize {
    (GUARD_BYTES + layout.offset(0, x, y, 0) as usize) / size_of::<u32>()
}

fn pixels(layout: &tile::Layout, [width, height]: [u32; 2]) -> impl Iterator<Item = usize> + '_ {
    (0..height).flat_map(move |y| (0..width).map(move |x| pixel_word(layout, x, y)))
}

fn stage_pixels(
    layout: &tile::Layout,
    extent: [u32; 2],
    source: &[u8],
    input: &mut [u32],
    output: &mut [u32],
) {
    input.fill(GUARD_WORD);
    output.fill(GUARD_WORD);
    for (at, raw) in pixels(layout, extent).zip(source.chunks_exact(4)) {
        let word = u32::from_le_bytes(raw.try_into().unwrap());
        input[at] = word;
        output[at] = !word;
    }
}

fn verify_pixels(
    layout: &tile::Layout,
    extent: [u32; 2],
    expected: &[u8],
    input: &[u32],
    output: &[u32],
) -> Result<Vec<u8>, String> {
    let guard_words = GUARD_BYTES / size_of::<u32>();
    for image in [input, output] {
        if image[..guard_words]
            .iter()
            .chain(&image[image.len() - guard_words..])
            .any(|&word| word != GUARD_WORD)
        {
            return Err("native image copy modified an image guard".into());
        }
    }
    let mut rgba8 = Vec::with_capacity(expected.len());
    for (index, (at, raw)) in pixels(layout, extent)
        .zip(expected.chunks_exact(4))
        .enumerate()
    {
        let actual = output[at].to_le_bytes();
        if input[at].to_le_bytes() != raw || actual != raw {
            return Err(format!("native image copy did not preserve texel {index}"));
        }
        rgba8.extend(actual);
    }
    let [width, height] = extent;
    let mip = &layout.mips[0];
    if width != mip.width || height != mip.height {
        for y in 0..mip.height {
            // The tail lanes may copy an initialized private texel to itself.
            let start = if y < height { width } else { 0 };
            for x in start..mip.width {
                let at = pixel_word(layout, x, y);
                if input[at] != GUARD_WORD || output[at] != GUARD_WORD {
                    return Err(
                        "native linear image copy modified its private image padding".into(),
                    );
                }
            }
        }
    }
    Ok(rgba8)
}

/// The two local, single-mip images are ordered as destination, then source.
pub(super) fn dispatch_native_copy(
    device: &Device,
    request: &Request,
    shader: &[u8],
    threads: [u32; 3],
    groups: [u32; 3],
    partial: Option<[u32; 3]>,
    [(destination, dest_tsharp), (source, source_tsharp)]: [(&Buffer<'_>, [u32; 8]); 2],
) -> Result<(), String> {
    let lowered = guest_buffer_dispatch::lower_exact(shader, 7)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, SRT_BYTES as u64, 8)?;
    let root_words = root.try_dwords()?;
    root_words[..8].copy_from_slice(&dest_tsharp);
    root_words[8..16].copy_from_slice(&source_tsharp);

    // Both host descriptors start at mip zero and cover the exact copied rectangle.
    let mut user_data = [0; 8];
    user_data[..2].copy_from_slice(&[root.va as u32, (root.va >> 32) as u32]);
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    let dispatch = pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads,
        groups,
        user_data: user_data.to_vec(),
        wave32: false,
    };
    match partial {
        Some(threads) => dispatch.emit_partial(&mut stream, threads)?,
        None => dispatch.emit(&mut stream),
    }
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, source, destination],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "image copy did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    Ok(())
}

/// Executes the captured instruction stream with privately rebound image views.
/// The source is the checked tight four-byte texel span at `source.mip.start`.
/// Returns actual readback after full copy/guard verification. Publication is caller-owned.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    source_mip: GuestSpan<'_>,
) -> Result<Output, String> {
    let (profile, views) = checked_plan(request, shader, srt)?;
    let extent = profile.extent();
    if source_mip.access != Access::ReadOnly
        || source_mip.guest_va != views.source.mip.start
        || source_mip.bytes.len() != views.pixel_bytes
    {
        return Err("image copy source must be the complete checked source mip".into());
    }
    let layout = native_layout(profile)?;
    let allocation_bytes = native_allocation_bytes(&layout) as u64;
    let mut source = device.alloc(allocation_bytes, DOMAIN_GTT)?;
    let mut destination = device.alloc(allocation_bytes, DOMAIN_GTT)?;
    let dest_tsharp = native_descriptor(destination.va, &layout, profile)?;
    let source_tsharp = native_descriptor(source.va, &layout, profile)?;
    stage_pixels(
        &layout,
        extent,
        source_mip.bytes,
        source.try_dwords()?,
        destination.try_dwords()?,
    );
    dispatch_native_copy(
        device,
        request,
        shader,
        THREADS,
        [
            extent[0].div_ceil(THREADS[0]),
            extent[1].div_ceil(THREADS[1]),
            1,
        ],
        None,
        [(&destination, dest_tsharp), (&source, source_tsharp)],
    )?;
    let rgba8 = verify_pixels(
        &layout,
        extent,
        source_mip.bytes,
        source.try_dwords()?,
        destination.try_dwords()?,
    )?;
    Ok(Output {
        destination: views.destination,
        rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Request {
        Request {
            dimensions: DIMENSIONS,
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: RSRC1,
            rsrc2: RSRC2,
            rsrc3: RSRC3,
            user_data: [0x4bf5_f678, 0x10, 0, 0, 0, 0, 0, 0],
        }
    }

    fn measured_srt() -> [u8; SRT_BYTES] {
        let mut bytes = [0; SRT_BYTES];
        let dwords = [
            0xfbc9_7e00u32,
            0xc3c0_0000,
            0x01ff_c1ff,
            0x91bb_0fac,
            0,
            0x0070_00b0,
            0x006b_0000,
            0x00fb_cad4,
            0xfbd0_3600,
            0xc3c0_0000,
            0x01ff_c1ff,
            0x91bb_0fac,
            0,
            0x0070_00b0,
            0x006b_0000,
            0x00fb_d18c,
        ];
        for (dest, value) in bytes.chunks_exact_mut(4).zip(dwords) {
            dest.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn span(bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va: 0x104b_f5f6_78,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn confines_the_guest_copy_to_the_measured_m0_slices() {
        let (profile, views) = plan(&request(), span(&measured_srt())).unwrap();
        assert_eq!(views.source.allocation, 0xfb_d036_0000..0xfb_d18c_0000);
        assert_eq!(views.source.mip, 0xfb_d08c_0000..0xfb_d18c_0000);
        assert_eq!(views.source.metadata, 0xfb_d18c_0000..0xfb_d18d_8000);
        assert_eq!(views.source.mip_metadata, 0xfb_d18c_8000..0xfb_d18d_8000);
        assert_eq!(views.destination.mip, 0xfb_c9d4_0000..0xfb_cad4_0000);
        assert_eq!(
            views.destination.mip_metadata,
            0xfb_cad4_8000..0xfb_cad5_8000
        );
        assert_eq!(RSRC2, pm4::rsrc2(8, [true, true, false], 1));
        let layout = native_layout(profile).unwrap();
        let native = TSharp(native_descriptor(0x12_3400_0000, &layout, profile).unwrap());
        assert_eq!(native.base_field(), 0x12_3401_0000);
        assert_eq!((native.width(), native.height()), (2048, 2048));
        assert_eq!(
            (native.ty(), native.format(), native.tile_mode()),
            (9, RGBA8_UINT, tile::S_64KB)
        );
        assert_eq!(
            (native.base_level(), native.last_level(), native.max_mip()),
            (0, 0, 0)
        );
        assert!(!native.compression_en());
    }

    #[test]
    fn confines_the_measured_mip_three_copy_to_its_data_and_dcc_slices() {
        let mut request = request();
        request.dimensions = [256, 256, 1];
        request.user_data[6..].copy_from_slice(&[3, 3]);
        let bytes = measured_srt();
        let (profile, views) = plan(&request, span(&bytes)).unwrap();
        assert_eq!(views.source.mip, 0xfb_d038_0000..0xfb_d03c_0000);
        assert_eq!(views.source.mip_metadata, 0xfb_d18c_2000..0xfb_d18c_3000);
        assert_eq!(views.destination.mip, 0xfb_c980_0000..0xfb_c984_0000);
        assert_eq!(
            views.destination.mip_metadata,
            0xfb_cad4_2000..0xfb_cad4_3000
        );
        let layout = native_layout(profile).unwrap();
        let native = TSharp(native_descriptor(0x12_3400_0000, &layout, profile).unwrap());
        assert_eq!((native.width(), native.height()), (256, 256));
        assert_eq!(native.base_level(), 0);
        assert_eq!(layout.total_size, 0x4_0000);

        let mut mixed = request;
        mixed.user_data[7] = 0;
        assert!(plan(&mixed, span(&bytes)).is_err());
        let mut partial = request;
        partial.dimensions[0] -= 8;
        assert!(plan(&partial, span(&bytes)).is_err());
        let mut offset = request;
        offset.user_data[4] = 1;
        assert!(plan(&offset, span(&bytes)).is_err());
    }

    #[test]
    fn rectangular_copy_keeps_logical_pixels_and_tiled_padding_separate() {
        let mut request = request();
        request.dimensions = RECT_DIMENSIONS;
        let words = [
            0xfbdc_1700u32,
            0xc3c0_0000,
            0x0167_c27f,
            0x91b0_0fac,
            0,
            0x0070_0000,
            0x006b_0000,
            0x00fb_dd07,
            0xfba8_ca00,
            0xc3c0_0000,
            0x0167_c27f,
            0x91b0_0fac,
            0,
            0x0070_0000,
            0x006b_0000,
            0x00fb_a9ba,
        ];
        let mut srt = [0; SRT_BYTES];
        for (bytes, word) in srt.chunks_exact_mut(4).zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        let (profile, views) = plan(&request, span(&srt)).unwrap();
        assert_eq!(views.source.mip, 0xfb_a8ca_0000..0xfb_a9ba_0000);
        assert_eq!(views.source.mip_metadata, 0xfb_a9ba_0000..0xfb_a9ba_f000);
        assert_eq!(views.destination.mip, 0xfb_dc17_0000..0xfb_dd07_0000);
        assert_eq!(views.pixel_bytes, 0xe1_0000);
        let layout = native_layout(profile).unwrap();
        assert_eq!(layout.total_size, 0xf0_0000);
        assert_eq!(layout.surface.height, 1536);

        request.dimensions[1] += 96;
        assert!(plan(&request, span(&srt)).is_err());
    }

    #[test]
    fn rejects_unmeasured_launches_or_aliases_even_when_a_view_is_structurally_valid() {
        let mut bytes = measured_srt();
        for index in 2..8 {
            let mut bad = request();
            bad.user_data[index] = 1;
            assert!(plan(&bad, span(&bytes)).is_err());
        }
        bytes.copy_within(0..32, 32);
        assert!(plan(&request(), span(&bytes)).is_err());
        for index in [4, 8, 12, 16, 20, 24] {
            let mut bad = measured_srt();
            bad[index + 1] ^= 0x10;
            assert!(plan(&request(), span(&bad)).is_err());
        }
        assert!(plan(&request(), span(&bytes[..SRT_BYTES - 1])).is_err());
        let profile = GuestCopy::Tiled(MIP_ZERO);
        assert!(native_descriptor(0x1000, &native_layout(profile).unwrap(), profile).is_err());
    }

    #[test]
    fn verifies_each_returned_texel_and_both_guards() {
        for profile in [MIP_ZERO, MIP_THREE] {
            let layout = native_layout(GuestCopy::Tiled(profile)).unwrap();
            let extent = profile.extent;
            let input: Vec<u8> = (0..GuestCopy::Tiled(profile).pixel_bytes())
                .map(|i| (i ^ (i >> 8)) as u8)
                .collect();
            let mut source = vec![0; native_allocation_bytes(&layout) / 4];
            let mut output = source.clone();
            stage_pixels(&layout, extent, &input, &mut source, &mut output);
            assert!(verify_pixels(&layout, extent, &input, &source, &output).is_err());
            output.copy_from_slice(&source);
            assert_eq!(
                verify_pixels(&layout, extent, &input, &source, &output).unwrap(),
                input
            );
            output[0] ^= 1;
            assert!(verify_pixels(&layout, extent, &input, &source, &output).is_err());
        }
    }

    #[test]
    fn protects_the_private_tail_of_the_partial_linear_workgroup() {
        let profile = GuestCopy::Linear { height: 150 };
        let layout = native_layout(profile).unwrap();
        let extent = profile.extent();
        let logical: Vec<u8> = (0..64 * 150 * 4).map(|i| (i ^ (i >> 5)) as u8).collect();
        let mut source = vec![0; native_allocation_bytes(&layout) / 4];
        let mut output = source.clone();
        stage_pixels(&layout, extent, &logical, &mut source, &mut output);
        assert!(verify_pixels(&layout, extent, &logical, &source, &output).is_err());
        output.copy_from_slice(&source);
        assert_eq!(
            verify_pixels(&layout, extent, &logical, &source, &output).unwrap(),
            logical
        );
        let first_tail = pixel_word(&layout, 0, 150);
        assert_eq!(source[first_tail], GUARD_WORD);
        output[first_tail] ^= 1;
        assert!(verify_pixels(&layout, extent, &logical, &source, &output).is_err());
    }

    #[test]
    fn preserves_r32_float_bits_with_exact_extent_and_guards() {
        let mut request = request();
        request.dimensions = R32_DIMENSIONS;
        let view = |base| {
            [
                base,
                0xc140_0000,
                0x004f_c00f,
                0x9000_0204,
                0,
                0x0070_0000,
                0,
                0,
            ]
        };
        let mut root: Vec<u8> = view(0x107d_c5b2u32)
            .into_iter()
            .chain(view(0x101a_8d3f))
            .flat_map(u32::to_le_bytes)
            .collect();
        let (profile, views) = plan(&request, span(&root)).unwrap();
        let bytes = 81_920;
        assert_eq!(views.source.mip, 0x10_1a8d_3f00..0x10_1a8d_3f00 + bytes);
        assert_eq!(
            views.destination.mip,
            0x10_7dc5_b200..0x10_7dc5_b200 + bytes
        );
        assert_eq!(views.destination.metadata, 0..0);
        let layout = native_layout(profile).unwrap();
        let descriptor = TSharp(native_descriptor(0x12_3400_0000, &layout, profile).unwrap());
        assert_eq!([descriptor.width(), descriptor.height()], [64, 320]);
        assert_eq!(descriptor.format(), R32_FLOAT);
        assert_eq!(descriptor.dst_sel(), R32_SELECTORS);
        assert_eq!(descriptor.tile_mode(), tile::LINEAR);

        let float_bits = [0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x0080_0001];
        let texels: Vec<u8> = float_bits
            .into_iter()
            .cycle()
            .take(bytes as usize / 4)
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut source = vec![0; native_allocation_bytes(&layout) / 4];
        let mut output = source.clone();
        stage_pixels(&layout, profile.extent(), &texels, &mut source, &mut output);
        assert!(verify_pixels(&layout, profile.extent(), &texels, &source, &output).is_err());
        output.copy_from_slice(&source);
        assert_eq!(
            verify_pixels(&layout, profile.extent(), &texels, &source, &output).unwrap(),
            texels
        );
        let last = pixel_word(&layout, 63, 319);
        output[last] ^= 1;
        assert!(verify_pixels(&layout, profile.extent(), &texels, &source, &output).is_err());
        let mut shorter = request;
        shorter.dimensions[1] -= 1;
        assert!(plan(&shorter, span(&root)).is_err());
        root[12] ^= 1;
        assert!(plan(&request, span(&root)).is_err());
    }

    #[test]
    #[ignore = "requires the two private 8mnbe9 linear image-copy snapshots"]
    fn validates_exact_linear_copies_from_the_capture() {
        let root =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_LINEAR_COPY_CAPTURE").unwrap());
        for (directory, height, srt_va, src, dst) in [
            (
                "compute-18-00104bbc00d0-0387",
                128,
                0x104bbdb958,
                0x101a950000,
                0x107ba28000,
            ),
            (
                "compute-19-00104bbc00d0-03b9",
                150,
                0x104bbdb918,
                0x1019b18d00,
                0x107bbf1a00,
            ),
        ] {
            let path = root.join(directory);
            let shader = std::fs::read(path.join("CS_16fb2540e1b92776.bin")).unwrap();
            let raw = std::fs::read(path.join("cs-srt.bin")).unwrap();
            let request = Request {
                dimensions: [64, height, 1],
                user_data: [srt_va as u32, (srt_va >> 32) as u32, 0, 0, 0, 0, 0, 0],
                ..request()
            };
            let with = |bytes| GuestSpan {
                guest_va: srt_va,
                bytes,
                access: Access::ReadOnly,
            };
            let views = validate(&request, &shader, with(&raw)).unwrap();
            let bytes = 256 * u64::from(height);
            for (view, base) in [(views.source, src), (views.destination, dst)] {
                assert_eq!(view.allocation, base..base + bytes);
                assert_eq!(view.mip, view.allocation);
                assert_eq!((view.metadata, view.mip_metadata), (0..0, 0..0));
            }
            let mut invalid_words = raw.clone();
            invalid_words[28] ^= 1;
            assert!(validate(&request, &shader, with(&invalid_words)).is_err());
            let mut alias = raw.clone();
            alias.copy_within(0..32, 32);
            assert!(validate(&request, &shader, with(&alias)).is_err());
        }
    }

    #[test]
    #[ignore = "requires an existing private 16fb2540e1b92776 shader and SRT capture"]
    fn validates_the_real_capture_and_lowers_its_instructions_without_changes() {
        let shader = std::env::var_os("AMD_DIRECT_IMAGE_COPY_SHADER").unwrap();
        let srt = std::env::var_os("AMD_DIRECT_IMAGE_COPY_SRT").unwrap();
        let mut shader = std::fs::read(shader).unwrap();
        let srt = std::fs::read(srt).unwrap();
        validate(&request(), &shader, span(&srt)).unwrap();
        guest_buffer_dispatch::lower_exact(&shader, 7).unwrap();
        shader[0] ^= 1;
        assert!(validate(&request(), &shader, span(&srt)).is_err());
    }
}
