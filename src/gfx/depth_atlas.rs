//! Private uncompressed D16_UNORM surface for the captured 32×8 NGG depth atlas.

use super::super::depth_stencil::{guarded_payload, guarded_plane};
use super::{
    Buffer, Context, Device, Duration, Stream, check_indirect_point_count, emit_mesh_programs,
    emit_mesh_stages, graphics_ring, ngg, submit_mesh, triangle_state,
};

pub const DEPTH_ATLAS_EXTENT: [u32; 2] = [32, 8];
pub const DEPTH_ATLAS_BYTES: usize = 32 * 8 * 2;
const STORAGE_BYTES: usize = 0x1_0000;
const POISON: u8 = 0xa5;

/// Ordered, privately staged D16 attachment with no native HTILE or stencil.
pub struct NativeDepthAtlas<'d> {
    buffer: Buffer<'d>,
}

impl<'d> NativeDepthAtlas<'d> {
    /// Stage all 256 little-endian D16_UNORM samples in top-down row order.
    pub fn upload(device: &'d Device, logical: &[u8]) -> Result<Self, String> {
        if logical.len() != DEPTH_ATLAS_BYTES {
            return Err("native depth atlas requires 256 tightly packed D16 pixels".into());
        }
        graphics_ring(device)?;
        check_address_config(device.gb_addr_cfg()?)?;
        let mut buffer = guarded_plane(device, STORAGE_BYTES, STORAGE_BYTES as u64)?;
        upload(logical, buffer.try_bytes()?);
        Ok(Self { buffer })
    }

    /// Read complete logical D16 bytes after a successful DB flush and fence.
    pub fn readback(&mut self) -> Result<Vec<u8>, String> {
        read_depth(self.buffer.try_bytes()?)
    }
}

/// Rebased shaders and input resources for the measured point-to-triangle draw.
pub struct NggDepthAtlasDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub gs_user: [u32; 9],
    pub point_count: u32,
    /// All resource BOs reachable from the validated geometry bindings.
    pub inputs: &'a [&'a Buffer<'d>],
    pub depth: &'a NativeDepthAtlas<'d>,
}

/// The eleven GS user words and private bindings for an extended depth-atlas draw.
pub struct NggDepthAtlas10d4Draw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub gs_user_data: [u32; 11],
    pub point_count: u32,
    /// All resource BOs reachable from the validated geometry bindings.
    pub inputs: &'a [&'a Buffer<'d>],
    pub depth: &'a NativeDepthAtlas<'d>,
}

enum DepthAtlasProgram<'a> {
    D1fd(&'a [u32; 9]),
    Gs703e(&'a [u32; 11]),
    Gs10d4(&'a [u32; 11]),
    Gs8d0f(&'a [u32; 11]),
}

/// Submit a one-instance allocating NGG point draw with D16 LEQUAL testing and writes.
///
/// # Safety
/// The caller must supply the audited D1FD/FEB8 GFX1036 programs and validate all reachable
/// geometry resources and dispatch bounds. Discard the attachment after a failed submission.
pub unsafe fn draw_ngg_depth_atlas(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDepthAtlasDraw<'_, '_>,
) -> Result<Duration, String> {
    draw_depth_atlas(
        device,
        context,
        [draw.geometry, draw.pixel],
        DepthAtlasProgram::D1fd(&draw.gs_user),
        draw.point_count,
        draw.inputs,
        draw.depth,
    )
}

/// Submit GS703E/FEB8 against the shared private D16 attachment.
///
/// # Safety
/// The shaders, points and inputs must come from the validated GS703E plan. Pass the
/// rebased root in GS words 4 and 5, the packed pointer in words 8 and 9, and a zero
/// selector in word 10. Discard the attachment after a failed submission.
pub unsafe fn draw_ngg_depth_atlas_703e(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDepthAtlas10d4Draw<'_, '_>,
) -> Result<Duration, String> {
    if !(1..=crate::guest_depth_atlas::MAX_EXTENDED_POINTS).contains(&draw.point_count)
        || draw.gs_user_data[10] != 0
    {
        return Err(
            "GS703E depth atlas requires a bounded direct point launch with no list".into(),
        );
    }
    draw_depth_atlas(
        device,
        context,
        [draw.geometry, draw.pixel],
        DepthAtlasProgram::Gs703e(&draw.gs_user_data),
        draw.point_count,
        draw.inputs,
        draw.depth,
    )
}

/// Submit GS10D4/FEB8 against the same private D16 attachment as the D1FD draw.
///
/// # Safety
/// The caller must supply the authenticated 43-VGPR GS10D4 program and the audited FEB8
/// program. The original user data, bound resources and point count must come from the
/// validated direct geometry plan for this draw. Discard the attachment after a failure.
pub unsafe fn draw_ngg_depth_atlas_10d4(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDepthAtlas10d4Draw<'_, '_>,
) -> Result<Duration, String> {
    draw_depth_atlas(
        device,
        context,
        [draw.geometry, draw.pixel],
        DepthAtlasProgram::Gs10d4(&draw.gs_user_data),
        draw.point_count,
        draw.inputs,
        draw.depth,
    )
}

/// Submit the authenticated weighted GS8D0F/FEB8 against the private D16 depth atlas.
///
/// # Safety
/// Supply the authenticated GS8D0F/FEB8 native pair and the resources and point count
/// proved by the weighted geometry check. Discard the attachment after a failure.
pub unsafe fn draw_ngg_depth_atlas_8d0f(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDepthAtlas10d4Draw<'_, '_>,
) -> Result<Duration, String> {
    if !(1..=crate::guest_depth_atlas::MAX_WEIGHTED_TABLE_POINTS).contains(&draw.point_count) {
        return Err("weighted depth atlas point count exceeds the checked profile".into());
    }
    draw_depth_atlas(
        device,
        context,
        [draw.geometry, draw.pixel],
        DepthAtlasProgram::Gs8d0f(&draw.gs_user_data),
        draw.point_count,
        draw.inputs,
        draw.depth,
    )
}

fn draw_depth_atlas(
    device: &Device,
    context: &Context<'_>,
    [geometry, pixel]: [&Buffer<'_>; 2],
    program: DepthAtlasProgram<'_>,
    point_count: u32,
    inputs: &[&Buffer<'_>],
    depth: &NativeDepthAtlas<'_>,
) -> Result<Duration, String> {
    check_indirect_point_count(point_count)?;
    if inputs.is_empty() {
        return Err("native depth atlas draw requires bound geometry inputs".into());
    }
    if context.query_reset_flags()? != 0 {
        return Err("preexisting graphics context reset".into());
    }
    let gs = ngg::shader_base(geometry)?;
    let ps = ngg::shader_base(pixel)?;
    let depth = &depth.buffer;
    let bound = [gs, ps, depth.va];
    for (index, address) in bound.iter().enumerate() {
        if bound[..index].contains(address) || inputs.iter().any(|input| input.va == *address) {
            return Err(
                "native depth atlas shaders, target and read inputs must be disjoint".into(),
            );
        }
    }
    let stream = depth_atlas_stream([gs, ps], program, depth.va, point_count);
    let mut references = vec![geometry, pixel, depth];
    references.extend_from_slice(inputs);
    submit_mesh(device, context, stream, &references, 0x2c)
}

fn depth_atlas_stream(
    addresses @ [gs, _]: [u64; 2],
    program: DepthAtlasProgram<'_>,
    depth: u64,
    point_count: u32,
) -> Stream {
    let (gs_rsrc, gs_user): (_, &[u32]) = match program {
        DepthAtlasProgram::D1fd(user) => ([0x022c_01c3, 0x0009_0012], user),
        DepthAtlasProgram::Gs703e(user) => ([0x022c_01c3, 0x0009_0016], user),
        // The original 44-VGPR allocation covers the authenticated 43-VGPR lower.
        DepthAtlasProgram::Gs10d4(user) => ([0x022c_014a, 0x0009_0016], user),
        DepthAtlasProgram::Gs8d0f(user) => ([0x022c_010a, 0x0009_0016], user),
    };
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    emit_attachment(&mut stream, depth);
    emit_mesh_programs(
        &mut stream,
        addresses,
        gs_rsrc,
        0x022c_0000,
        gs_user,
        &[0, 0],
    );
    emit_mesh_stages(&mut stream, 0x80, &[0]);
    emit_depth_raster(&mut stream);
    stream.draw_points(point_count);
    stream
}

fn check_address_config(config: u32) -> Result<(), String> {
    let pipes = config & 7;
    let interleave = config >> 3 & 7;
    let packers = config >> 8 & 7;
    if pipes != 2 || interleave != 0 || packers > 1 {
        return Err(format!(
            "unsupported GFX1036 D16 GB_ADDR_CONFIG {config:#010x}"
        ));
    }
    Ok(())
}

fn pixel_offsets() -> impl Iterator<Item = usize> {
    // AddrLib's GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO for 2 bytes per element,
    // 4 pipes and 1 or 2 packers, restricted to one 32×8 view with zero pipe XOR.
    const X_BITS: [usize; 5] = [2, 8, 0x20, 0x80, 0x200];
    const Y_BITS: [usize; 3] = [4, 0x10, 0x40];
    let axis = |value: usize, bits: &[usize]| {
        bits.iter().enumerate().fold(0, |address, (bit, mask)| {
            address ^ (mask * (value >> bit & 1))
        })
    };
    (0..8).flat_map(move |y| {
        let row = axis(y, &Y_BITS);
        (0..32).map(move |x| row ^ axis(x, &X_BITS))
    })
}

fn upload(logical: &[u8], storage: &mut [u8]) {
    storage[..STORAGE_BYTES].fill(POISON);
    for (at, texel) in pixel_offsets().zip(logical.chunks_exact(2)) {
        storage[at..at + 2].copy_from_slice(texel);
    }
}

fn read_depth(storage: &[u8]) -> Result<Vec<u8>, String> {
    let storage = guarded_payload(storage, STORAGE_BYTES)?;
    // The address equation covers exactly these two 256-byte islands.
    if storage[0x100..0x200]
        .iter()
        .chain(&storage[0x300..])
        .any(|&byte| byte != POISON)
    {
        return Err("native D16 atlas changed attachment padding".into());
    }
    let mut depth = Vec::with_capacity(DEPTH_ATLAS_BYTES);
    for at in pixel_offsets() {
        depth.extend_from_slice(&storage[at..at + 2]);
    }
    Ok(depth)
}

fn emit_attachment(stream: &mut Stream, depth: u64) {
    let base = (depth >> 8) as u32;
    let high = (depth >> 40) as u32;
    stream.set_context(0x028000, &[0x60, 1]); // Disable depth and stencil compression.
    stream.set_context(0x028008, &[0x0200_0000, 0, 0x0800_0000, 0]); // Mip/slice zero, no HTILE.
    stream.set_context(0x02801c, &[0x0007_001f]); // DB_DEPTH_SIZE_XY.
    stream.set_context(0x02803c, &[1 << 28]); // RESOURCE_LEVEL.
    // D16_UNORM, 64KB_Z_X, ZRANGE_PRECISION. No stencil attachment or compression.
    stream.set_context(0x028040, &[0x8000_0181, 0, base, 0, base, 0]);
    stream.set_context(0x028068, &[high, 0, high, 0, 0]);
    stream.set_context(0x028abc, &[0]); // DB_HTILE_SURFACE.
}

fn emit_depth_raster(stream: &mut Stream) {
    const VIEW: u32 = 0x0008_0020;
    stream.set_context(0x028030, &[0, VIEW]); // Screen scissor.
    stream.set_context(0x028204, &[0x8000_0000, 0x3fff_3fff]); // Window scissor.
    stream.set_context(0x02820c, &[0xffff]); // PA_SC_CLIPRECT_RULE.
    stream.set_context(0x028234, &[0, 0, 0]); // Screen offset, no CB writes or color shader masks.
    stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]); // Generic scissor.
    stream.set_context(0x028250, &[0x8000_0000, VIEW]); // Viewport 0 scissor.
    stream.set_context(0x0282d0, &[0, 0x3f80_0000]); // Viewport 0 depth range.
    stream.set_context(
        0x02843c,
        &[
            0x4180_0000,
            0x4180_0000,
            0xc080_0000,
            0x4080_0000,
            0x3f80_0000,
            0,
        ],
    );
    stream.set_context(0x028800, &[0x0070_0736, 0, 0x00cc_0010, 0]); // LEQUAL, depth writes, no stencil.
    stream.set_context(0x028810, &[0x0008_0000, 0x0100_024a]); // Clip and back-face cull.
    stream.set_context(0x028818, &[0x43f]); // PA_CL_VTE_CNTL.
    stream.set_context(0x028a48, &[0x22, 0x7602_01bc]); // PA_SC_MODE_CNTL_0/1.
    stream.set_context(0x028b78, &[0xf0]); // D16_UNORM polygon-offset format, offset disabled.
    stream.set_context(0x028be0, &[0]); // No multisampling.
    stream.set_context(
        0x028be8,
        &[0x45ff_effe, 0x3f80_0000, 0x44ff_bffe, 0x3f80_0000],
    );
    stream.set_context(0x028c38, &[u32::MAX, u32::MAX]); // PA_SC_AA_MASK.
    stream.set_context(0x028c4c, &[0x6000]); // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.
    stream.set_uconfig(0x030928, &[0, 0]); // Index and restart state.
    stream.set_uconfig(0x030988, &[0]); // GE_USER_VGPR_EN.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_d16_offsets_match_raphael_addrlib() {
        check_address_config(2).unwrap();
        check_address_config(0x102).unwrap();
        assert!(check_address_config(4).is_err());
        let mut offsets: Vec<_> = pixel_offsets().collect();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for offset in &offsets {
            for byte in (*offset as u64).to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        assert_eq!(hash, 4621304106742644005);
        offsets.sort_unstable();
        assert!(
            offsets
                .into_iter()
                .eq((0..0x100).chain(0x200..0x300).step_by(2))
        );
    }

    #[test]
    fn d16_readback_retains_logical_values_and_checks_all_padding() {
        let rows: Vec<_> = (0..256u16).flat_map(|v| (v * 257).to_le_bytes()).collect();
        let mut storage = vec![POISON; STORAGE_BYTES * 2];
        upload(&rows, &mut storage);
        assert_eq!(read_depth(&storage).unwrap(), rows);
        for offset in [0x1ff, 0x300, STORAGE_BYTES, storage.len() - 1] {
            storage[offset] ^= 1;
            assert!(read_depth(&storage).is_err());
            storage[offset] ^= 1;
        }
    }

    #[test]
    fn packets_bind_z16_without_stencil_or_htile_and_enable_lequal() {
        let mut stream = Stream::default();
        emit_attachment(&mut stream, 0x1210_5ef6_0000);
        emit_depth_raster(&mut stream);
        assert!(stream.dw.windows(8).any(|words| words
            == [
                0xc006_6900,
                0x10,
                0x8000_0181,
                0,
                0x105e_f600,
                0,
                0x105e_f600,
                0,
            ]));
        assert!(
            stream
                .dw
                .windows(7)
                .any(|words| words == [0xc005_6900, 0x1a, 0x12, 0, 0x12, 0, 0])
        );
        assert!(
            stream
                .dw
                .windows(6)
                .any(|words| words == [0xc004_6900, 2, 0x0200_0000, 0, 0x0800_0000, 0])
        );
        assert!(
            stream
                .dw
                .windows(3)
                .any(|words| words == [0xc001_6900, 7, 0x0007_001f])
        );
        assert!(
            stream
                .dw
                .windows(6)
                .any(|words| words == [0xc004_6900, 0x200, 0x0070_0736, 0, 0x00cc_0010, 0])
        );
    }

    #[test]
    fn gs10d4_packets_use_original_resources_and_all_eleven_user_words() {
        let user = [
            0x0141_6cd0,
            0x10,
            0x0749_d790,
            0x10,
            0x4c4f_1f10,
            0x10,
            0x4c4f_1c18,
            0x10,
            0x4ab1_6c29,
            0x0643_1080,
            0,
        ];
        let addresses = [0x1067_4c5a00, 0x1055_c0b400];
        let stream = depth_atlas_stream(
            addresses,
            DepthAtlasProgram::Gs10d4(&user),
            0x10cc_c60000,
            84,
        );
        assert!(
            stream
                .dw
                .windows(4)
                .any(|words| words == [0xc002_7600, 0x8a, 0x022c_014a, 0x0009_0016])
        );
        assert!(
            stream
                .dw
                .windows(13)
                .any(|words| words[..2] == [0xc00b_7600, 0x8c] && words[2..] == user)
        );
        assert!(stream.dw.ends_with(&[0xc001_2d00, 84, 2]));
        let weighted = depth_atlas_stream(
            [0x1067_4c6800, addresses[1]],
            DepthAtlasProgram::Gs8d0f(&user),
            0x10cc_c60000,
            143,
        );
        assert!(
            weighted
                .dw
                .windows(4)
                .any(|words| words == [0xc002_7600, 0x8a, 0x022c_010a, 0x0009_0016])
        );
        assert!(
            weighted
                .dw
                .windows(13)
                .any(|words| words[..2] == [0xc00b_7600, 0x8c] && words[2..] == user)
        );
        assert!(weighted.dw.ends_with(&[0xc001_2d00, 143, 2]));

        let d1fd_user = user[..9].try_into().unwrap();
        let d1fd = depth_atlas_stream(
            addresses,
            DepthAtlasProgram::D1fd(d1fd_user),
            0x10cc_c60000,
            35,
        );
        assert!(
            d1fd.dw
                .windows(4)
                .any(|words| words == [0xc002_7600, 0x8a, 0x022c_01c3, 0x0009_0012])
        );
        assert!(
            d1fd.dw
                .windows(11)
                .any(|words| words[..2] == [0xc009_7600, 0x8c] && words[2..] == user[..9])
        );
        assert!(d1fd.dw.ends_with(&[0xc001_2d00, 35, 2]));
    }

    #[test]
    fn gs703e_packets_bind_the_packed_pointer_in_users_eight_and_nine() {
        let user = [
            0,
            0,
            0,
            0,
            0x4bc0_52b0,
            0x10,
            0,
            0,
            0x4f2b_8bcd,
            0x00ad_0080,
            0,
        ];
        let stream = depth_atlas_stream(
            [0x1066_865e00, 0x1055_c0b400],
            DepthAtlasProgram::Gs703e(&user),
            0x10cc_c60000,
            21,
        );
        assert!(
            stream
                .dw
                .windows(4)
                .any(|words| words == [0xc002_7600, 0x8a, 0x022c_01c3, 0x0009_0016])
        );
        assert!(
            stream
                .dw
                .windows(13)
                .any(|words| words[..2] == [0xc00b_7600, 0x8c] && words[2..] == user)
        );
        assert!(stream.dw.ends_with(&[0xc001_2d00, 21, 2]));
    }
}
