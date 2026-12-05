//! Native copies of the measured 8- and 16-byte block chains and full block atlas.
//! Read and publish only the selected mip's physical range. A shared 4 KiB tail
//! must be captured after preceding writes, and only its selected level's actual
//! elements are replaced.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_image_copy::{
    INITIATOR, RSRC1, RSRC2, RSRC3, SRT_BYTES, THREADS, dispatch_native_copy, validate_shader,
};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::tile::{self, Layout};
use std::ops::Range;

pub use crate::guest_image_copy::Request;

const BLOCK_FORMAT: u32 = 75;
const COMPACT_BLOCK_FORMAT: u32 = 62;
const BLOCK_SIDE: u32 = 512;
const MEDIUM_BLOCK_SIDE: u32 = 256;
const SMALL_BLOCK_SIDE: u32 = 64;
const ATLAS_SIDE: u32 = 1452;
const ATLAS_BYTES: u64 = 17_145_856;
const GUARD_BYTES: usize = 64 * 1024;
const GUARD: u8 = 0xd5;
const VA_LIMIT: u64 = 1 << 48;

#[derive(Debug, PartialEq, Eq)]
pub struct View {
    pub allocation: Range<u64>,
    /// A complete physical storage range, including other mips if in the tail.
    pub mip: Range<u64>,
    pub level: u32,
    /// Number of raw block elements along each side of the selected mip.
    pub side: u32,
    pub shared_tail: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub source: View,
    pub destination: View,
}

pub struct Output {
    pub destination: View,
    /// Native readback packed into the destination's guest layout, preserving
    /// all other levels and padding within the returned physical range.
    pub guest_bytes: Vec<u8>,
}

struct Plan {
    views: Views,
    source: Layout,
    destination: Layout,
    format: &'static tile::Format,
    selectors: u32,
}

#[derive(Clone, Copy)]
enum Profile {
    SourceChain,
    MediumSourceChain,
    SmallSourceChain,
    SourceSingle,
    Destination,
    MediumDestination,
    SmallDestination,
    CompactSourceChain,
    CompactSourceSingle,
    CompactDestination,
    FullAtlas,
}

fn range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    match address.checked_add(bytes).filter(|&end| end <= VA_LIMIT) {
        Some(end) if address != 0 && address.is_multiple_of(alignment) => Ok(address..end),
        _ => Err(format!(
            "block copy range {address:#x}+{bytes:#x} is invalid"
        )),
    }
}

fn check_span(span: GuestSpan<'_>, expected: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != expected.start
        || span.bytes.len() as u64 != expected.end - expected.start
    {
        return Err(format!(
            "block copy requires the exact read-only span {expected:#x?}"
        ));
    }
    Ok(())
}

fn measured_view(
    bytes: &[u8],
    profile: Profile,
    level: u32,
    format: &tile::Format,
) -> Result<(View, Layout), String> {
    let words: [u32; 8] =
        std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    let fields = [
        words[1] & !0xff,
        words[2],
        words[3],
        words[4],
        words[5],
        words[6],
        words[7],
    ];
    let (expected, allocation_bytes, first_tail) = match profile {
        Profile::SourceChain => (
            [0xc4b0_0000, 0x007f_c07f, 0x9019_0fac, 0, 0x0070_0090, 0, 0],
            0x555700,
            10,
        ),
        Profile::MediumSourceChain => (
            [0xc4b0_0000, 0x003f_c03f, 0x9018_0fac, 0, 0x0070_0080, 0, 0],
            0x155700,
            9,
        ),
        Profile::SmallSourceChain => (
            [0xc4b0_0000, 0x000f_c00f, 0x9016_0fac, 0, 0x0070_0060, 0, 0],
            0x15700,
            7,
        ),
        Profile::SourceSingle => ([0x04b0_0000, 0, 0x9010_0fac, 0, 0x0070_0000, 0, 0], 256, 1),
        Profile::Destination => (
            [0xc4b0_0000, 0x007f_c07f, 0x905b_0fac, 0, 0x0070_00b0, 0, 0],
            0x556000,
            6,
        ),
        Profile::MediumDestination => (
            [0xc4b0_0000, 0x003f_c03f, 0x905a_0fac, 0, 0x0070_00a0, 0, 0],
            0x156000,
            5,
        ),
        Profile::SmallDestination => (
            [0xc4b0_0000, 0x000f_c00f, 0x9058_0fac, 0, 0x0070_0080, 0, 0],
            0x16000,
            3,
        ),
        Profile::CompactSourceChain => (
            [0xc3e0_0000, 0x000f_c00f, 0x9016_022c, 0, 0x0070_0060, 0, 0],
            0xad00,
            7,
        ),
        Profile::CompactSourceSingle => (
            [0x03e0_0000, 0, 0x9010_022c, 0, 0x0070_0000, 0, 0],
            0x100,
            1,
        ),
        Profile::CompactDestination => (
            [0xc3e0_0000, 0x000f_c00f, 0x9058_022c, 0, 0x0070_0080, 0, 0],
            0xb000,
            2,
        ),
        Profile::FullAtlas => (
            [0xc3e0_0000, 0x016a_c16a, 0x9050_022c, 0, 0x0070_0000, 0, 0],
            ATLAS_BYTES,
            1,
        ),
    };
    let texture = TSharp(words);
    if fields != expected || texture.format() != format.number {
        return Err("block copy requires the measured uncompressed UINT descriptors".into());
    }
    let layout = Layout::new(&texture.surface(format, texture.max_mip() + 1, 1)?)?;
    if layout.total_size != allocation_bytes || layout.first_tail_level != first_tail {
        return Err("block copy layout differs from the measured allocation".into());
    }
    let allocation = range(
        texture.base_field(),
        allocation_bytes,
        u64::from(layout.base_align),
    )?;
    let selected = &layout.mips[level as usize];
    let start = allocation.start + selected.offset;
    Ok((
        View {
            allocation,
            mip: start..start + selected.size,
            level,
            side: selected.width,
            shared_tail: selected.in_tail,
        },
        layout,
    ))
}

fn plan(request: &Request, srt: GuestSpan<'_>) -> Result<Plan, String> {
    let root_va = u64::from(request.user_data[0]) | u64::from(request.user_data[1]) << 32;
    let root = range(root_va, SRT_BYTES as u64, 8)?;
    check_span(srt, &root)?;

    let destination_level = request.user_data[6];
    let source_level = request.user_data[7];
    let flags = u32::from_le_bytes(srt.bytes[12..16].try_into().unwrap());
    let (source_profile, destination_profile, base_side, format_number) =
        match (flags, destination_level, source_level) {
            (0x905b_0fac, 0..=9, source) if source == destination_level => (
                Profile::SourceChain,
                Profile::Destination,
                BLOCK_SIDE,
                BLOCK_FORMAT,
            ),
            (0x905b_0fac, 10 | 11, 0) => (
                Profile::SourceSingle,
                Profile::Destination,
                BLOCK_SIDE,
                BLOCK_FORMAT,
            ),
            (0x905a_0fac, 0..=8, source) if source == destination_level => (
                Profile::MediumSourceChain,
                Profile::MediumDestination,
                MEDIUM_BLOCK_SIDE,
                BLOCK_FORMAT,
            ),
            (0x905a_0fac, 9 | 10, 0) => (
                Profile::SourceSingle,
                Profile::MediumDestination,
                MEDIUM_BLOCK_SIDE,
                BLOCK_FORMAT,
            ),
            (0x9058_0fac, 0..=6, source) if source == destination_level => (
                Profile::SmallSourceChain,
                Profile::SmallDestination,
                SMALL_BLOCK_SIDE,
                BLOCK_FORMAT,
            ),
            (0x9058_0fac, 7 | 8, 0) => (
                Profile::SourceSingle,
                Profile::SmallDestination,
                SMALL_BLOCK_SIDE,
                BLOCK_FORMAT,
            ),
            (0x9058_022c, 0..=6, source) if source == destination_level => (
                Profile::CompactSourceChain,
                Profile::CompactDestination,
                SMALL_BLOCK_SIDE,
                COMPACT_BLOCK_FORMAT,
            ),
            (0x9058_022c, 7 | 8, 0) => (
                Profile::CompactSourceSingle,
                Profile::CompactDestination,
                SMALL_BLOCK_SIDE,
                COMPACT_BLOCK_FORMAT,
            ),
            (0x9050_022c, 0, 0) => (
                Profile::FullAtlas,
                Profile::FullAtlas,
                ATLAS_SIDE,
                COMPACT_BLOCK_FORMAT,
            ),
            _ => return Err("unmeasured source or destination block copy mip".into()),
        };
    let format = tile::format(format_number).ok_or("missing native block copy format")?;
    let side = (base_side >> destination_level).max(1);
    if request.dimensions != [side, side, 1]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
        || request.user_data[2..6] != [0; 4]
    {
        return Err("block copy requires the measured full zero-offset 2D dispatch".into());
    }
    let (destination_view, destination) = measured_view(
        &srt.bytes[..32],
        destination_profile,
        destination_level,
        format,
    )?;
    let (source_view, source) =
        measured_view(&srt.bytes[32..], source_profile, source_level, format)?;
    let ranges = [&root, &source_view.allocation, &destination_view.allocation];
    for (i, lhs) in ranges.iter().enumerate() {
        if ranges[i + 1..]
            .iter()
            .any(|rhs| lhs.start < rhs.end && rhs.start < lhs.end)
        {
            return Err("block copy SRT, source, and destination allocations overlap".into());
        }
    }
    if source_view.side != side || destination_view.side != side {
        return Err("block copy mip sizes differ from the launch".into());
    }
    Ok(Plan {
        views: Views {
            source: source_view,
            destination: destination_view,
        },
        source,
        destination,
        format,
        selectors: flags & 0xfff,
    })
}

/// Validates the program and both address-tagged guest views without a GPU.
pub fn validate(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Views, String> {
    validate_shader(shader)?;
    Ok(plan(request, srt)?.views)
}

fn native_descriptor(allocation: u64, layout: &Layout, plan: &Plan) -> Result<[u32; 8], String> {
    range(
        allocation,
        layout.total_size + 2 * GUARD_BYTES as u64,
        GUARD_BYTES as u64,
    )?;
    let base = allocation + GUARD_BYTES as u64;
    let last = layout.surface.width - 1;
    Ok([
        (base >> 8) as u32,
        (base >> 40) as u32 | plan.format.number << 20 | (last & 3) << 30,
        1 << 31 | last << 14 | last >> 2,
        9 << 28 | tile::S_64KB << 20 | plan.selectors,
        0,
        4 << 20,
        0,
        0,
    ])
}

/// Offsets relative to the physical mip range, including positions in the shared tail.
fn elements(layout: &Layout, level: u32) -> impl Iterator<Item = usize> + '_ {
    let mip = &layout.mips[level as usize];
    (0..mip.rows).flat_map(move |y| {
        (0..mip.cols).map(move |x| (layout.offset(level, x, y, 0) - mip.offset) as usize)
    })
}

fn stage(plan: &Plan, source_tiled: &[u8], native: &Layout, input: &mut [u8], output: &mut [u8]) {
    let element_bytes = native.surface.bytes as usize;
    input.fill(GUARD);
    output.fill(GUARD);
    for (guest, host) in elements(&plan.source, plan.views.source.level).zip(elements(native, 0)) {
        let value = &source_tiled[guest..guest + element_bytes];
        let host = GUARD_BYTES + host;
        input[host..host + element_bytes].copy_from_slice(value);
        for (dest, byte) in output[host..host + element_bytes].iter_mut().zip(value) {
            *dest = !byte;
        }
    }
}

fn verify_padding(image: &[u8], native: &Layout) -> Result<(), String> {
    let element_bytes = native.surface.bytes as usize;
    let bytes = native.total_size as usize;
    let end = GUARD_BYTES + bytes;
    if image[..GUARD_BYTES]
        .iter()
        .chain(&image[end..])
        .any(|&b| b != GUARD)
    {
        return Err("native block copy modified a guard".into());
    }
    let mip = &native.mips[0];
    if (mip.cols * mip.rows) as usize * element_bytes != bytes {
        let mut occupied = vec![false; bytes / element_bytes];
        for offset in elements(native, 0) {
            occupied[offset / element_bytes] = true;
        }
        if image[GUARD_BYTES..end]
            .chunks_exact(element_bytes)
            .zip(occupied)
            .any(|(block, live)| !live && block.iter().any(|&b| b != GUARD))
        {
            return Err("native block copy modified image padding".into());
        }
    }
    Ok(())
}

fn verify_and_pack(
    plan: &Plan,
    native: &Layout,
    source_tiled: &[u8],
    destination_before: &[u8],
    input: &[u8],
    output: &[u8],
) -> Result<Vec<u8>, String> {
    let element_bytes = native.surface.bytes as usize;
    verify_padding(input, native)?;
    verify_padding(output, native)?;
    let mut updated = destination_before.to_vec();
    let source = elements(&plan.source, plan.views.source.level);
    let destination = elements(&plan.destination, plan.views.destination.level);
    for (index, ((src, dst), host)) in source.zip(destination).zip(elements(native, 0)).enumerate()
    {
        let expected = &source_tiled[src..src + element_bytes];
        let host = GUARD_BYTES + host;
        let block = &output[host..host + element_bytes];
        if input[host..host + element_bytes] != *expected || block != expected {
            return Err(format!(
                "native block copy did not preserve element {index}"
            ));
        }
        updated[dst..dst + element_bytes].copy_from_slice(block);
    }
    Ok(updated)
}

/// Executes the captured shader with detached, single-mip native views. Both
/// raw input spans must cover the exact physical mip ranges returned by validate.
/// The caller owns ordering and publication of the returned destination bytes.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    source_tiled: GuestSpan<'_>,
    destination_before: GuestSpan<'_>,
) -> Result<Output, String> {
    validate_shader(shader)?;
    let plan = plan(request, srt)?;
    check_span(source_tiled, &plan.views.source.mip)?;
    check_span(destination_before, &plan.views.destination.mip)?;

    let side = plan.views.destination.side;
    let native = Layout::new(&tile::Surface::new_2d(
        tile::S_64KB,
        plan.format,
        side,
        side,
        1,
        1,
    ))?;
    let bytes = native.total_size + 2 * GUARD_BYTES as u64;
    let mut input = device.alloc(bytes, DOMAIN_GTT)?;
    let mut output = device.alloc(bytes, DOMAIN_GTT)?;
    let src = native_descriptor(input.va, &native, &plan)?;
    let dst = native_descriptor(output.va, &native, &plan)?;
    stage(
        &plan,
        source_tiled.bytes,
        &native,
        input.try_bytes()?,
        output.try_bytes()?,
    );

    // The program has no inter-lane communication and builds XY as group*8+laneXY.
    // Sub-8 mips use a single group; shrink its XY size to match the guest partial group.
    let active_side = side.min(THREADS[0]);
    let groups = side.div_ceil(active_side);
    let remainder = side % active_side;
    let partial = (remainder != 0).then_some([remainder, remainder, 1]);
    dispatch_native_copy(
        device,
        request,
        shader,
        [active_side, active_side, 1],
        [groups, groups, 1],
        partial,
        [(&output, dst), (&input, src)],
    )?;
    let guest_bytes = verify_and_pack(
        &plan,
        &native,
        source_tiled.bytes,
        destination_before.bytes,
        input.try_bytes()?,
        output.try_bytes()?,
    )?;
    Ok(Output {
        destination: plan.views.destination,
        guest_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK_BYTES: usize = 16;
    const ROOT: u64 = 0x10_4bf3_f168;
    const DESTINATION_WORDS: [u32; 8] = [
        0x0461_0000,
        0xc4b0_0008,
        0x007f_c07f,
        0x905b_0fac,
        0,
        0x0070_00b0,
        0,
        0,
    ];
    const SOURCE_CHAIN_WORDS: [u32; 8] = [
        0xfbc8_d800,
        0xc4b0_0000,
        0x007f_c07f,
        0x9019_0fac,
        0,
        0x0070_0090,
        0,
        0,
    ];

    fn snapshot(address: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va: address,
            bytes,
            access: Access::ReadOnly,
        }
    }

    fn request(destination: u32, source: u32) -> Request {
        let side = (BLOCK_SIDE >> destination).max(1);
        Request {
            dimensions: [side, side, 1],
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: RSRC1,
            rsrc2: RSRC2,
            rsrc3: RSRC3,
            user_data: [
                ROOT as u32,
                (ROOT >> 32) as u32,
                0,
                0,
                0,
                0,
                destination,
                source,
            ],
        }
    }

    #[test]
    fn full_atlas_requires_disjoint_single_mip_and_zero_origin() {
        let dest = [
            0x10d8_9980,
            0xc3e0_0000,
            0x016a_c16a,
            0x9050_022c,
            0,
            0x0070_0000,
            0,
            0,
        ];
        let mut source = dest;
        source[0] = 0x10d7_93e0;
        let mut srt: Vec<u8> = dest
            .into_iter()
            .chain(source)
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut req = request(0, 0);
        req.dimensions = [1452, 1452, 1];
        let plan = plan(&req, snapshot(ROOT, &srt)).unwrap();
        assert_eq!(plan.format.number, 62);
        for view in [&plan.views.source, &plan.views.destination] {
            assert_eq!(view.mip, view.allocation);
            assert_eq!(view.mip.end - view.mip.start, 17_145_856);
            assert_eq!((view.side, view.level, view.shared_tail), (1452, 0, false));
        }
        req.user_data[2] = 1;
        assert!(super::plan(&req, snapshot(ROOT, &srt)).is_err());
        req.user_data[2] = 0;
        req.dimensions[1] = 1451;
        assert!(super::plan(&req, snapshot(ROOT, &srt)).is_err());
        req.dimensions[1] = 1452;
        srt[32..36].copy_from_slice(&dest[0].to_le_bytes());
        assert!(super::plan(&req, snapshot(ROOT, &srt)).is_err());
    }

    #[test]
    #[ignore = "requires the private measured two full atlas copy snapshots"]
    fn validates_captured_full_atlas_copies() {
        let root =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_FULL_ATLAS_CAPTURE").unwrap());
        for (index, dest) in [(485, 0x10_d899_8000), (486, 0x10_d99f_2000)] {
            let (request, shader, srt) = captured_copy(&root, index);
            let root_va = u64::from(request.user_data[0]) | u64::from(request.user_data[1]) << 32;
            let views = validate(&request, &shader, snapshot(root_va, &srt)).unwrap();
            assert_eq!(views.source.mip, 0x10_d793_e000..0x10_d899_8000);
            assert_eq!(views.destination.mip, dest..dest + 17_145_856);
        }
    }

    #[test]
    fn compact_block_copy_keeps_the_tail_and_singleton_sources_distinct() {
        let dest = [
            0x04a6_ae00u32,
            0xc4b0_0008,
            0x000f_c00f,
            0x9058_0fac,
            0,
            0x0070_0080,
            0,
            0,
        ];
        let source = [
            0xfbc8_3300u32,
            0xc4b0_0000,
            0x000f_c00f,
            0x9016_0fac,
            0,
            0x0070_0060,
            0,
            0,
        ];
        let single = [
            0xfbc8_3200u32,
            0x04b0_0000,
            0,
            0x9010_0fac,
            0,
            0x0070_0000,
            0,
            0,
        ];
        for (destination_level, source_level, side, descriptor) in [
            (0, 0, 64, source),
            (3, 3, 8, source),
            (7, 0, 1, single),
            (8, 0, 1, single),
        ] {
            let root: Vec<_> = dest
                .into_iter()
                .chain(descriptor)
                .flat_map(u32::to_le_bytes)
                .collect();
            let mut req = request(destination_level, source_level);
            assert!(plan(&req, snapshot(ROOT, &root)).is_err());
            req.dimensions = [side, side, 1];
            let plan = plan(&req, snapshot(ROOT, &root)).unwrap();
            let destination = plan.views.destination;
            assert_eq!(destination.allocation, 0x804_a6ae_0000..0x804_a6af_6000);
            assert_eq!(destination.side, side);
            assert_eq!(destination.shared_tail, destination_level >= 3);
            if destination.shared_tail {
                assert_eq!(destination.mip, 0x804_a6ae_0000..0x804_a6ae_1000);
            }
        }
    }

    #[test]
    fn repacks_only_the_selected_elements_of_a_shared_tail() {
        let root: Vec<u8> = DESTINATION_WORDS
            .into_iter()
            .chain(SOURCE_CHAIN_WORDS)
            .flat_map(u32::to_le_bytes)
            .collect();
        let plan = plan(&request(7, 7), snapshot(ROOT, &root)).unwrap();
        assert_eq!(plan.views.source.mip.end - plan.views.source.mip.start, 256);
        assert_eq!(plan.views.destination.mip, 0x804_6100_0000..0x804_6100_1000);
        assert!(plan.views.destination.shared_tail);
        let format = tile::format(BLOCK_FORMAT).unwrap();
        let native = Layout::new(&tile::Surface::new_2d(tile::S_64KB, format, 4, 4, 1, 1)).unwrap();
        let native_bytes = native.total_size as usize + 2 * GUARD_BYTES;
        let source: Vec<_> = (0..=255).collect();
        let destination = vec![0xa5; 4096];
        let mut native_input = vec![0; native_bytes];
        let mut native_output = vec![0; native_bytes];
        stage(
            &plan,
            &source,
            &native,
            &mut native_input,
            &mut native_output,
        );
        assert!(
            verify_and_pack(
                &plan,
                &native,
                &source,
                &destination,
                &native_input,
                &native_output,
            )
            .is_err()
        );
        // Model successful native output to exercise the checked guest repack.
        native_output.copy_from_slice(&native_input);
        let updated = verify_and_pack(
            &plan,
            &native,
            &source,
            &destination,
            &native_input,
            &native_output,
        )
        .unwrap();
        for level in 6..12 {
            for at in elements(&plan.destination, level) {
                let block = &updated[at..at + BLOCK_BYTES];
                if level != 7 {
                    assert_eq!(block, [0xa5; BLOCK_BYTES]);
                }
            }
        }
        for (src, dest) in elements(&plan.source, 7).zip(elements(&plan.destination, 7)) {
            assert_eq!(
                updated[dest..dest + BLOCK_BYTES],
                source[src..src + BLOCK_BYTES]
            );
        }
        let last = native_output.len() - 1;
        native_output[last] ^= 1;
        assert!(
            verify_and_pack(
                &plan,
                &native,
                &source,
                &destination,
                &native_input,
                &native_output,
            )
            .is_err()
        );
    }

    fn captured_copy(root: &std::path::Path, index: usize) -> (Request, Vec<u8>, Vec<u8>) {
        let entry = std::fs::read_dir(root)
            .unwrap()
            .flatten()
            .find(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&format!("compute-{index:02}-"))
            })
            .unwrap();
        let path = entry.path();
        let launch = std::fs::read_to_string(path.join("manifest.txt")).unwrap();
        let shader = std::fs::read(path.join("CS_16fb2540e1b92776.bin")).unwrap();
        let root = std::fs::read(path.join("cs-srt.bin")).unwrap();
        let first_line = launch.lines().next().unwrap();
        let launch_dims = first_line.split_once(" threads ").unwrap().1;
        let mut fields = launch_dims.split_whitespace();
        let dimensions = std::array::from_fn(|_| fields.next().unwrap().parse::<u32>().unwrap());
        let read_register = |name: &str| {
            let value = launch
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .unwrap();
            u32::from_str_radix(value.trim().trim_start_matches("0x"), 16).unwrap()
        };
        let request = Request {
            dimensions,
            threads: ["X", "Y", "Z"]
                .map(|axis| read_register(&format!("COMPUTE_NUM_THREAD_{axis} "))),
            initiator: u32::from_str_radix(fields.nth(1).unwrap().trim_start_matches("0x"), 16)
                .unwrap(),
            rsrc1: read_register("COMPUTE_PGM_RSRC1 "),
            rsrc2: read_register("COMPUTE_PGM_RSRC2 "),
            rsrc3: read_register("COMPUTE_PGM_RSRC3 "),
            user_data: std::array::from_fn(|index| {
                read_register(&format!("COMPUTE_USER_DATA_{index} "))
            }),
        };
        (request, shader, root)
    }

    #[test]
    #[ignore = "requires the private measured mip-one BC3 copy snapshots"]
    fn validates_captured_medium_block_chain() {
        let root =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_MEDIUM_BLOCK_CAPTURE").unwrap());
        for level in 0..3 {
            let (request, shader, mut srt) = captured_copy(&root, 146 + level * 2);
            let root_va = u64::from(request.user_data[0]) | u64::from(request.user_data[1]) << 32;
            let views = validate(&request, &shader, snapshot(root_va, &srt)).unwrap();
            assert_eq!(views.source.allocation, 0xfbc1e10000..0xfbc1f65700);
            assert_eq!(views.destination.allocation, 0x80507e00000..0x80507f56000);
            for view in [&views.source, &views.destination] {
                assert_eq!([view.level, view.side], [level as u32, 256 >> level]);
                assert_eq!(
                    view.mip.end - view.mip.start,
                    u64::from(view.side * view.side * 16)
                );
                assert!(!view.shared_tail);
            }
            srt[32 + 21] ^= 1;
            assert!(validate(&request, &shader, snapshot(root_va, &srt)).is_err());
        }
    }

    #[test]
    fn compact_copy_checks_both_channels_and_guards_and_preserves_other_tail_mips() {
        let mut destination_words = DESTINATION_WORDS;
        destination_words[1..4].copy_from_slice(&[0xc3e0_0008, 0x000f_c00f, 0x9058_022c]);
        destination_words[5] = 0x0070_0080;
        let mut source_words = SOURCE_CHAIN_WORDS;
        source_words[1..4].copy_from_slice(&[0xc3e0_0000, 0x000f_c00f, 0x9016_022c]);
        source_words[5] = 0x0070_0060;
        let root: Vec<_> = destination_words
            .into_iter()
            .chain(source_words)
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut request = request(6, 6);
        request.dimensions = [1, 1, 1];
        let plan = plan(&request, snapshot(ROOT, &root)).unwrap();
        let native = Layout::new(&tile::Surface::new_2d(
            tile::S_64KB,
            plan.format,
            1,
            1,
            1,
            1,
        ))
        .unwrap();
        let descriptor = TSharp(native_descriptor(0x100000, &native, &plan).unwrap());
        assert_eq!([descriptor.format(), descriptor.dst_sel()], [62, 0x22c]);

        const PIXEL: [u8; 8] = [0x11, 0x42, 0xe4, 0x80, 0x27, 0xcb, 0x80, 0x62];
        let mut source = vec![0xa6; 0x100];
        source[..8].copy_from_slice(&PIXEL);
        let destination = vec![0xab; 0x1000];
        let native_size = native.total_size as usize + 2 * GUARD_BYTES;
        let mut native_input = vec![0; native_size];
        let mut native_output = vec![0; native_size];
        stage(
            &plan,
            &source,
            &native,
            &mut native_input,
            &mut native_output,
        );
        let check = |input: &[u8], output: &[u8]| {
            verify_and_pack(&plan, &native, &source, &destination, input, output)
        };
        assert!(check(&native_input, &native_output).is_err());

        native_output.copy_from_slice(&native_input);
        let updated = check(&native_input, &native_output).unwrap();
        let mut expected = destination.clone();
        expected[0x300..0x308].copy_from_slice(&PIXEL);
        assert_eq!(updated, expected);
        native_output[GUARD_BYTES + 4] ^= 1;
        assert!(check(&native_input, &native_output).is_err());
        native_output[GUARD_BYTES + 4] ^= 1;
        native_output[GUARD_BYTES + 8] ^= 1;
        assert!(check(&native_input, &native_output).is_err());
        native_output[GUARD_BYTES + 8] ^= 1;
        native_output[native_size - 1] ^= 1;
        assert!(check(&native_input, &native_output).is_err());
    }

    #[test]
    #[ignore = "requires the nine private format-62 copy snapshots"]
    fn validates_all_nine_captured_format_62_launches() {
        let root = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_COMPACT_BLOCK_COPY_CAPTURE").unwrap(),
        );
        let source_offsets = [0x2d00, 0xd00, 0x500, 0x300, 0x200, 0x100, 0, 0, 0];
        let source_lengths = [
            0x8000, 0x2000, 0x800, 0x200, 0x100, 0x100, 0x100, 0x100, 0x100,
        ];
        let source_bases = [0xfbc1b60000; 7]
            .into_iter()
            .chain([0xfbc1b50000, 0xfbc1b40000]);
        for (level, src_base) in source_bases.enumerate() {
            let (request, shader, srt) = captured_copy(&root, 42 + level * 2);
            let root_va = u64::from(request.user_data[0]) | u64::from(request.user_data[1]) << 32;
            let views = validate(&request, &shader, snapshot(root_va, &srt)).unwrap();
            let source_start = src_base + source_offsets[level];
            assert_eq!(
                views.source.mip,
                source_start..source_start + source_lengths[level]
            );
            assert_eq!(views.source.level, if level < 7 { level as u32 } else { 0 });
            assert!(!views.source.shared_tail);
            let destination_base = 0x8051a856000;
            let (offset, len) = match level {
                0 => (0x3000, 0x8000),
                1 => (0x1000, 0x2000),
                _ => (0, 0x1000),
            };
            let dst_start = destination_base + offset;
            assert_eq!(views.destination.mip, dst_start..dst_start + len);
            assert_eq!(views.destination.level, level as u32);
            assert_eq!(views.destination.shared_tail, level >= 2);
            assert_eq!(views.source.side, (64 >> level).max(1));
            assert_eq!(views.destination.side, views.source.side);
        }
    }

    #[test]
    #[ignore = "requires the existing private 16fb block-copy snapshots"]
    fn validates_all_twelve_captured_launches() {
        let root =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_BLOCK_COPY_CAPTURE").unwrap());
        let mut levels = [false; 12];
        for i in (27..=49).step_by(2) {
            let (request, shader, root) = captured_copy(&root, i);
            let root_va = u64::from(request.user_data[0]) | u64::from(request.user_data[1]) << 32;
            let views = validate(&request, &shader, snapshot(root_va, &root)).unwrap();
            let level = (i - 27) / 2;
            assert_eq!(views.destination.level, level as u32);
            assert_eq!(views.destination.shared_tail, level >= 6);
            assert_eq!(
                views.source.level,
                if level >= 10 { 0 } else { level as u32 }
            );
            assert!(!views.source.shared_tail);
            levels[level] = true;
        }
        assert_eq!(levels, [true; 12]);
    }
}
