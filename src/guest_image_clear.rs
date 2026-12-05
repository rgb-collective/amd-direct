//! Native R32_UINT clear for the captured 2048-square texture's mip tail.
//!
//! The guest view uses PS5 R_X_64KB tiling. The shader clears a separate native
//! standard-swizzle image, and only the selected mip's verified pixels are placed
//! back in the guest tile. Other mips in the same allocation retain their bytes.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch;
pub use crate::guest_dcc::Output;
use crate::guest_texture::TSharp;
use crate::{gfx, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const THREADS: [u32; 3] = [8, 8, 1];
pub const INITIATOR: u32 = 0x61;
pub const RSRC1: u32 = 0x402c_0081;
pub const RSRC2: u32 = 0xb98;
pub const RSRC3: u32 = 0;
pub const SHADER_BYTES: usize = 48;
pub const GUEST_TAIL_BYTES: usize = 64 * 1024;

const SHADER_SHA256: [u8; 32] = [
    0x30, 0x25, 0x87, 0x59, 0xdf, 0x06, 0x3e, 0xdf, 0x99, 0x1d, 0x26, 0x55, 0x6e, 0x1a, 0xa9, 0x46,
    0xb4, 0xc6, 0xb4, 0x85, 0x42, 0x8b, 0xc8, 0xbc, 0xce, 0x4a, 0xae, 0x63, 0xb0, 0xbf, 0xac, 0xc1,
];
const R32_UINT: u32 = 20;
const SELECT_X: u32 = 0x204;
const BASE_EXTENT: u32 = 2048;
const MIP_COUNT: u32 = 12;
const MIP_TAIL_CLEAR_COLOR: u32 = 0xffff_8080;
const VA_LIMIT: u64 = 1 << 48;
const NATIVE_TILE_BYTES: usize = 64 * 1024;
const NATIVE_ALLOCATION_BYTES: usize = 3 * NATIVE_TILE_BYTES;
const GUARD_WORD: u32 = 0x7983_b51a;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Guest thread dimensions under initiator 0x61.
    pub dimensions: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    /// Inline T#, followed by the four dwords consumed by IMAGE_STORE.
    pub user_data: [u32; 12],
}

struct Plan {
    target: Range<u64>,
    mip: u32,
    side: u32,
    fill: u32,
    guest_layout: tile::Layout,
    native_layout: tile::Layout,
}

impl Plan {
    fn native_dispatch(&self) -> ([u32; 3], [u32; 3]) {
        // The shader uses group ID * 8 + local ID. All sub-8 mips use a single
        // group, so a smaller local size exactly represents their active lanes.
        let local = self.side.min(THREADS[0]);
        let groups = self.side / local;
        ([local, local, 1], [groups, groups, 1])
    }

    fn native_descriptor(&self, allocation_base: u64) -> Result<[u32; 8], String> {
        if allocation_base == 0
            || !allocation_base.is_multiple_of(NATIVE_TILE_BYTES as u64)
            || allocation_base > VA_LIMIT - NATIVE_ALLOCATION_BYTES as u64
        {
            return Err("invalid native image clear allocation address".into());
        }
        let base = allocation_base + NATIVE_TILE_BYTES as u64;
        let last = self.side - 1;
        Ok([
            (base >> 8) as u32,
            (base >> 40) as u32 | R32_UINT << 20 | (last & 3) << 30,
            1 << 31 | last << 14 | last >> 2, // resource level and base extent
            13 << 28 | tile::S_64KB << 20 | SELECT_X, // 2D array, one mip
            0,                                // base and last array slice 0
            4 << 20,                          // performance hint
            0,
            0,
        ])
    }
}

fn plan(request: &Request) -> Result<Plan, String> {
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("unsupported image clear initiator, local size, or resource registers".into());
    }
    let [w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3] = request.user_data;
    let guest_view = TSharp([w0, w1, w2, w3, w4, w5, w6, w7]);
    let level = guest_view.base_level();
    if !(5..MIP_COUNT).contains(&level)
        || w1 & !0xff != 0xc140_0000
        || w2 != 0x01ff_c1ff
        || w3 != (0x91b0_0204 | level << 16 | level << 12)
        || [w4, w5, w6, w7] != [0, 0x0070_00b0, 0, 0]
    {
        return Err("image clear requires the measured uncompressed R32_UINT mip view".into());
    }
    let side = BASE_EXTENT >> level;
    if request.dimensions != [side, side, 1] {
        return Err("image clear dispatch does not cover its mip exactly".into());
    }
    let base = guest_view.base_field();
    if base == 0
        || !base.is_multiple_of(GUEST_TAIL_BYTES as u64)
        || base > VA_LIMIT - GUEST_TAIL_BYTES as u64
        || (v0 != MIP_TAIL_CLEAR_COLOR && !(level >= 6 && v0 == 0))
        || [v1, v2, v3] != [0, base as u32, (base >> 32) as u32]
    {
        return Err("invalid image clear mip-tail address or clear data".into());
    }

    let format = tile::format(R32_UINT).ok_or("missing R32_UINT tile format")?;
    let guest = guest_view.surface(format, MIP_COUNT, 1)?;
    let guest_layout = tile::Layout::new(&guest)?;
    let mip = &guest_layout.mips[level as usize];
    if !mip.in_tail || mip.offset != 0 || mip.size != GUEST_TAIL_BYTES as u64 {
        return Err("image clear view must reside in the first guest mip-tail tile".into());
    }
    let native = tile::Surface::new_2d(tile::S_64KB, format, side, side, 1, 1);
    let native_layout = tile::Layout::new(&native)?;
    if native_layout.total_size != NATIVE_TILE_BYTES as u64 {
        return Err("image clear native surface must fit one standard-swizzle tile".into());
    }
    Ok(Plan {
        target: base..base + GUEST_TAIL_BYTES as u64,
        mip: level,
        side,
        fill: v0,
        guest_layout,
        native_layout,
    })
}

fn validate_plan(request: &Request, shader: &[u8]) -> Result<Plan, String> {
    let plan = plan(request)?;
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHADER_SHA256 {
        return Err("image clear shader differs from the audited capture".into());
    }
    Ok(plan)
}

/// Returns the complete guest mip-tail tile. The caller must validate it for
/// read and write access and snapshot it at the dispatch's position in the queue.
pub fn validate(request: &Request, shader: &[u8]) -> Result<Range<u64>, String> {
    Ok(validate_plan(request, shader)?.target)
}

fn verify_and_retile(plan: &Plan, native: &[u32], previous: &[u8]) -> Result<Vec<u8>, String> {
    if std::mem::size_of_val(native) != NATIVE_ALLOCATION_BYTES
        || previous.len() != GUEST_TAIL_BYTES
    {
        return Err("image clear returned an unexpected allocation size".into());
    }
    let mut expected = vec![GUARD_WORD; native.len()];
    let mut guest = previous.to_vec();
    for y in 0..plan.side {
        for x in 0..plan.side {
            let native_byte = NATIVE_TILE_BYTES + plan.native_layout.offset(0, x, y, 0) as usize;
            let native_word = native_byte / size_of::<u32>();
            expected[native_word] = plan.fill;
            let guest_byte = plan.guest_layout.offset(plan.mip, x, y, 0) as usize;
            guest[guest_byte..guest_byte + size_of::<u32>()]
                .copy_from_slice(&native[native_word].to_le_bytes());
        }
    }
    if let Some(word) = native
        .iter()
        .zip(&expected)
        .position(|(actual, expected)| actual != expected)
    {
        return Err(format!(
            "image clear touched the wrong value at native dword {word:#x}"
        ));
    }
    Ok(guest)
}

/// Runs the verified image store on a private native image, validates the
/// complete output and guards, then returns the selected mip in its guest tile.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    initial_tail: &[u8],
) -> Result<Output, String> {
    let plan = validate_plan(request, shader)?;
    if initial_tail.len() != GUEST_TAIL_BYTES {
        return Err(format!(
            "image clear requires {GUEST_TAIL_BYTES} initial tail bytes"
        ));
    }
    let lowered = guest_buffer_dispatch::lower_exact(shader, 7)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut image = device.alloc(NATIVE_ALLOCATION_BYTES as u64, DOMAIN_GTT)?;
    let mut user_data = request.user_data;
    user_data[..8].copy_from_slice(&plan.native_descriptor(image.va)?);
    image.try_dwords()?.fill(GUARD_WORD);

    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let (threads, groups) = plan.native_dispatch();
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads,
        groups,
        user_data: user_data.to_vec(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let wait =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &[&ib, &code, &image], TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "image clear did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    Ok(Output {
        guest_va: plan.target.start,
        guest_bytes: verify_and_retile(&plan, image.try_dwords()?, initial_tail)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(level: u32) -> Request {
        let side = BASE_EXTENT >> level;
        Request {
            dimensions: [side, side, 1],
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: RSRC1,
            rsrc2: RSRC2,
            rsrc3: RSRC3,
            user_data: [
                0xfbd0_3600,
                0xc140_0000,
                0x01ff_c1ff,
                0x91b0_0204 | level << 16 | level << 12,
                0,
                0x0070_00b0,
                0,
                0,
                0,
                0,
                0xd036_0000,
                0xfb,
            ],
        }
    }

    fn colored_request(level: u32) -> Request {
        let mut measured = request(level);
        measured.user_data[0] = 0xfbce_de00;
        measured.user_data[8] = MIP_TAIL_CLEAR_COLOR;
        measured.user_data[10] = 0xcede_0000;
        measured
    }

    #[test]
    fn rebases_every_captured_mip_and_matches_its_invocation_count() {
        assert_eq!(RSRC2, pm4::rsrc2(12, [true, true, true], 1));
        for level in 6..MIP_COUNT {
            let plan = plan(&request(level)).unwrap();
            assert_eq!(plan.target, 0xfbd0_3600_00..0xfbd0_3700_00);
            let descriptor = TSharp(plan.native_descriptor(0x12_3400_0000).unwrap());
            assert_eq!(descriptor.base_field(), 0x12_3401_0000);
            assert_eq!(descriptor.ty(), 13);
            assert_eq!(descriptor.format(), R32_UINT);
            assert_eq!(descriptor.tile_mode(), tile::S_64KB);
            assert_eq!([descriptor.width(), descriptor.height()], [plan.side; 2]);
            assert_eq!(
                [
                    descriptor.base_level(),
                    descriptor.last_level(),
                    descriptor.max_mip()
                ],
                [0; 3]
            );
            assert_eq!([descriptor.depth(), descriptor.base_array()], [0; 2]);
            let (threads, groups) = plan.native_dispatch();
            for axis in 0..2 {
                assert_eq!(threads[axis] * groups[axis], plan.side);
                assert_eq!(
                    (groups[axis] - 1) * THREADS[axis] + (threads[axis] - 1),
                    plan.side - 1
                );
            }
        }
    }

    #[test]
    fn rejects_unmeasured_or_compressed_views_and_out_of_range_launches() {
        assert!(plan(&request(5)).is_err());
        assert!(plan(&request(12)).is_err());
        for (word, bit) in [
            (0, 1),
            (1, 1 << 20),
            (3, 1 << 16),
            (4, 1),
            (6, 1 << 21),
            (8, 1),
        ] {
            let mut request = request(6);
            request.user_data[word] ^= bit;
            assert!(plan(&request).is_err());
        }
        let mut bad = request(6);
        bad.dimensions[0] -= 1;
        assert!(plan(&bad).is_err());
    }

    #[test]
    fn validates_the_colored_mip_five_through_eleven_without_overwriting_neighbors() {
        for level in 5..MIP_COUNT {
            let plan = plan(&colored_request(level)).unwrap();
            assert_eq!(plan.target, 0xfbce_de00_00..0xfbce_df00_00);
            assert_eq!(plan.fill, MIP_TAIL_CLEAR_COLOR);
            if level != 5 {
                continue;
            }
            assert_eq!(plan.native_dispatch(), (THREADS, [8, 8, 1]));
            let descriptor = TSharp(plan.native_descriptor(0x12_3400_0000).unwrap());
            assert_eq!([descriptor.width(), descriptor.height()], [64; 2]);
            let previous = vec![0x7e; GUEST_TAIL_BYTES];
            let mut native = vec![GUARD_WORD; NATIVE_ALLOCATION_BYTES / size_of::<u32>()];
            let mut expected = previous.clone();
            for y in 0..64 {
                for x in 0..64 {
                    let at = (NATIVE_TILE_BYTES + plan.native_layout.offset(0, x, y, 0) as usize)
                        / size_of::<u32>();
                    native[at] = MIP_TAIL_CLEAR_COLOR;
                    let start = plan.guest_layout.offset(level, x, y, 0) as usize;
                    expected[start..start + size_of::<u32>()]
                        .copy_from_slice(&MIP_TAIL_CLEAR_COLOR.to_le_bytes());
                }
            }
            assert_eq!(
                verify_and_retile(&plan, &native, &previous).unwrap(),
                expected
            );
            assert_eq!(
                expected
                    .chunks_exact(4)
                    .filter(|texel| *texel == MIP_TAIL_CLEAR_COLOR.to_le_bytes())
                    .count(),
                64 * 64
            );
            let first = NATIVE_TILE_BYTES + plan.native_layout.offset(0, 0, 0, 0) as usize;
            native[first / size_of::<u32>()] = 0;
            assert!(verify_and_retile(&plan, &native, &previous).is_err());
        }
        let mut wrong_color = colored_request(5);
        wrong_color.user_data[8] ^= 1;
        assert!(plan(&wrong_color).is_err());
        assert!(plan(&colored_request(4)).is_err());
    }

    #[test]
    fn copies_only_verified_texels_and_preserves_every_other_guest_byte() {
        let previous = vec![0x7e; GUEST_TAIL_BYTES];
        let mut stitched = previous.clone();
        let mut touched = vec![false; GUEST_TAIL_BYTES / size_of::<u32>()];
        let mut offsets_hash = 0xcbf29ce484222325u64;
        for level in 6..MIP_COUNT {
            let plan = plan(&request(level)).unwrap();
            let mut native = vec![GUARD_WORD; NATIVE_ALLOCATION_BYTES / size_of::<u32>()];
            for y in 0..plan.side {
                for x in 0..plan.side {
                    let at =
                        (NATIVE_TILE_BYTES + plan.native_layout.offset(0, x, y, 0) as usize) / 4;
                    native[at] = 0;
                    let guest_byte = plan.guest_layout.offset(level, x, y, 0);
                    for byte in guest_byte.to_le_bytes() {
                        offsets_hash = (offsets_hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                    }
                    let guest = guest_byte as usize / 4;
                    assert!(!touched[guest], "guest mips share a texel");
                    touched[guest] = true;
                }
            }
            stitched = verify_and_retile(&plan, &native, &stitched).unwrap();
            native[0] ^= 1;
            assert!(verify_and_retile(&plan, &native, &stitched).is_err());
        }
        for (i, word) in stitched.chunks_exact(4).enumerate() {
            assert_eq!(word, &[if touched[i] { 0 } else { 0x7e }; 4]);
        }
        // Mesa AddrLib GFX10 non-RB+, 16 pipes, SW_64KB_R_X, 32 bits/texel,
        // 2048 square with 12 mips, hash over row-ordered addresses at mips 6–11.
        assert_eq!(offsets_hash, 2470365445870921188);
    }

    #[test]
    #[ignore = "requires an existing private 2d3014d7b63a5573 shader capture"]
    fn audited_capture_lowers_without_changes() {
        let path = std::env::var_os("AMD_DIRECT_IMAGE_CLEAR_SHADER")
            .expect("AMD_DIRECT_IMAGE_CLEAR_SHADER");
        let mut bytes = std::fs::read(path).unwrap();
        for level in 5..MIP_COUNT {
            validate(&colored_request(level), &bytes).unwrap();
        }
        for level in 6..MIP_COUNT {
            validate(&request(level), &bytes).unwrap();
        }
        assert_eq!(
            guest_buffer_dispatch::lower_exact(&bytes, 7).unwrap().vgprs,
            7
        );
        bytes[0] ^= 1;
        assert!(validate(&request(6), &bytes).is_err());
    }
}
