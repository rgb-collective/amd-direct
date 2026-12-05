//! Native execution for the captured wave64 color-volume compute dispatch.
//!
//! The audited program reads two scalar tables and a 2D source image, then writes one 3D
//! image. It uses no other guest pointers. Both texture descriptors are rebuilt against
//! private linear BOs. Output writeback preserves guest tiling and padding.

use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device, IpType, Wait};
use crate::gfx;
use crate::guest_resources::{Access, GuestResources, GuestSpan};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{pm4, tile};
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::sync::OnceLock;
use std::time::Duration;

pub const GROUPS: [u32; 3] = [5, 5, 33];
pub const THREADS: [u32; 3] = [8, 8, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC1: u32 = 0x402c_0286;
pub const RSRC2: u32 = 0x0000_0b88;
pub const RSRC3: u32 = 0;
pub const SHADER_DWORDS: usize = 3196;
pub const SRT_BYTES: usize = 0x50;
pub const CONSTANTS_40_BYTES: usize = 0x7c;
pub const CONSTANTS_48_OFFSET: u64 = 0x720;
pub const CONSTANTS_48_BYTES: usize = 0x26c;
pub const INPUT_FORMAT: u32 = 77; // RGBA32F
pub const OUTPUT_FORMAT: u32 = 71; // RGBA16F
pub const INPUT_EXTENT: [u32; 3] = [2, 2, 1];
pub const OUTPUT_EXTENT: [u32; 3] = [33, 33, 33];

const SHADER_SHA256: [u8; 32] = [
    0x45, 0x86, 0xa7, 0xa5, 0x5f, 0xd8, 0xfd, 0xfd, 0x38, 0x1b, 0x1f, 0x2c, 0x56, 0x4c, 0xef, 0x33,
    0x08, 0x90, 0x38, 0xb5, 0x31, 0xa7, 0x7c, 0x35, 0x3e, 0x6d, 0xff, 0xf0, 0x0c, 0x77, 0x92, 0x3a,
];
const GUEST_VA_LIMIT: u64 = 1 << 48;
const MAX_TEXTURE_BYTES: u64 = 64 * 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(2);
const CACHED_DATA_ALIGNMENT: u64 = 8;
const RGBA8_UNORM: u32 = 56;
const TILED_SOURCE_WORDS: [u32; 7] = [0x0380_0000, 0, 0x9050_0fac, 0, 0x0070_0000, 0, 0];
const TILED_SOURCE_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 4],
}

pub enum ImageBytes<'a> {
    /// Complete texels in the original uncompressed guest texture layout.
    GuestTiled(GuestSpan<'a>),
    /// Resolved, tightly packed texels in the descriptor's original format.
    Packed(GuestSpan<'a>),
}

pub struct Inputs<'a> {
    /// Captured bytes at s[2:3]. Two texture descriptors followed by scalar table pointers.
    pub srt: GuestSpan<'a>,
    /// [0] covers SRT +0x40's pointer; [1] covers SRT +0x48's pointer plus 0x720.
    pub constants: [GuestSpan<'a>; 2],
    pub input_image: ImageBytes<'a>,
    /// The original output allocation bytes, including padding, before execution.
    pub output_before: GuestSpan<'a>,
}

pub struct Output<'d> {
    pub guest_va: u64,
    pub guest_descriptor: [u32; 8],
    pub guest_bytes: Vec<u8>,
    pub native_descriptor: [u32; 8],
    pub native_surface: tile::Surface,
    pub native_bytes: Vec<u8>,
    /// Keeps the native descriptor's address valid for follow-on work.
    pub buffer: Buffer<'d>,
}

struct ImagePlan {
    t: TSharp,
    guest_va: u64,
    guest: tile::Layout,
    native: tile::Layout,
}

struct TexturePlan {
    input: ImagePlan,
    output: ImagePlan,
    input_native: Vec<u8>,
    output_native: Vec<u8>,
}

impl ImagePlan {
    fn new(t: TSharp, is_output: bool) -> Result<Self, String> {
        if t.ty() != if is_output { 10 } else { 9 }
            || t.base_level() != 0
            || t.last_level() != 0
            || t.max_mip() != 0
            || t.base_array() != 0
            || (!is_output && t.0[4] & 0x3fff != 0)
            || t.0[5] & 0xf > u32::from(is_output)
        {
            return Err(
                "LUT dispatch requires a single-mip 2D source and a single-mip 3D output".into(),
            );
        }
        if t.0[6] & (0xff00_0000 | 3 << 20) != 0 || t.0[7] != 0 {
            return Err(
                "LUT dispatch requires uncompressed texture storage with no DCC metadata".into(),
            );
        }
        if t.tile_mode() == tile::Z_X_64KB {
            return Err("LUT dispatch color image cannot use the depth tile layout".into());
        }

        let (expected_format, expected_extent) = if is_output {
            (OUTPUT_FORMAT, OUTPUT_EXTENT)
        } else {
            (INPUT_FORMAT, INPUT_EXTENT)
        };
        let mut source_words: [u32; 7] = t.0[1..].try_into().unwrap();
        source_words[0] &= !0xff; // The base address may differ between launches.
        let tiled_rgba8 = !is_output && source_words == TILED_SOURCE_WORDS;
        let legacy_view = t.format() == expected_format
            && [t.width(), t.height(), 1 + t.depth()] == expected_extent;
        if !legacy_view && !tiled_rgba8 {
            return Err(
                "LUT dispatch requires a captured 2×2 RGBA32F or tiled 1×1 RGBA8 source and 33³ RGBA16F output"
                    .into(),
            );
        }
        let format = tile::format(t.format()).ok_or("unknown LUT texture format")?;
        if (0..4).any(|c| matches!(t.dst_sel() >> (3 * c) & 7, 2 | 3)) || t.0[3] >> 25 & 7 > 5 {
            return Err(format!(
                "unsupported LUT image format or view {}",
                format.name
            ));
        }

        let surface = t.surface(format, 1, 1)?;
        let guest = tile::Layout::new(&surface)?;
        let native = tile::Layout::new(&surface.with_mode(tile::LINEAR))?;
        if tiled_rgba8 && guest.total_size != TILED_SOURCE_BYTES as u64 {
            return Err("LUT RGBA8 source differs from the captured 4 KiB tile".into());
        }
        if guest.total_size > MAX_TEXTURE_BYTES || native.total_size > MAX_TEXTURE_BYTES {
            return Err("LUT image exceeds the texture allocation budget".into());
        }
        let guest_va = t.base_field() & !(u64::from(surface.pipe_bank_xor) << 8);
        image_range(guest_va, guest.total_size, u64::from(guest.base_align))?;
        Ok(Self {
            t,
            guest_va,
            guest,
            native,
        })
    }

    fn native_descriptor(&self, address: u64, bytes: u64) -> Result<[u32; 8], String> {
        image_range(
            address,
            self.native.total_size,
            u64::from(self.native.base_align),
        )?;
        if bytes < self.native.total_size {
            return Err("LUT native BO does not cover its texture".into());
        }
        let mut descriptor = self.t.retargeted(address, tile::LINEAR).0;
        descriptor[1] &= !(1 << 29);
        descriptor[2] = descriptor[2] & (0xfff | 0x3fff << 14) | (1 << 31); // RESOURCE_LEVEL
        descriptor[4] &= 0x1fff; // only 3D depth; a 2D source was checked to have zero custom pitch
        descriptor[5] = descriptor[5] & (1 << 23 | 1) | 4 << 20; // corner samples and 3D UAV view
        descriptor[6] = 0;
        descriptor[7] = 0;
        Ok(descriptor)
    }

    fn upload_tiled(&self, span: GuestSpan<'_>) -> Result<Vec<u8>, String> {
        check_span_address(span, self.guest_va)?;
        if self.t.format() == RGBA8_UNORM && span.bytes.len() != TILED_SOURCE_BYTES {
            return Err("LUT RGBA8 source needs the complete 4 KiB guest tile".into());
        }
        if span.bytes.len() as u64 > self.guest.total_size {
            return Err("LUT tiled capture exceeds its texture layout".into());
        }
        // retile checks coverage of every element. Last-block padding may be omitted.
        let (_, bytes) = tile::retile(&self.guest.surface, span.bytes, tile::LINEAR)?;
        Ok(bytes)
    }

    fn upload_packed(&self, span: GuestSpan<'_>) -> Result<Vec<u8>, String> {
        check_span_address(span, self.guest_va)?;
        let mut levels = self.native.surface.blank_levels()?;
        let base = &mut levels[0];
        if span.bytes.len() != base.data.len() {
            return Err(
                "LUT packed capture size differs from its texture extent and format".into(),
            );
        }
        base.data.copy_from_slice(span.bytes);
        tile::tile(&self.native.surface, &levels)
    }

    fn writeback(&self, native: &[u8], original: &[u8]) -> Result<Vec<u8>, String> {
        let levels = tile::detile(&self.native.surface, native)?;
        let mut bytes = original.to_vec();
        tile::tile_into(&self.guest.surface, &levels, &mut bytes)?;
        Ok(bytes)
    }
}

pub fn validate_shader(request: &Request, words: &[u32]) -> Result<(), String> {
    check_launch(request)?;
    if words.len() != SHADER_DWORDS {
        return Err("LUT compute shader length differs from the audited capture".into());
    }
    let mut digest = Sha256::new();
    for word in words {
        digest.update(word.to_le_bytes());
    }
    if digest.finalize().as_slice() != SHADER_SHA256 {
        return Err("LUT compute shader differs from the audited capture".into());
    }
    Ok(())
}

fn check_launch(request: &Request) -> Result<(), String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("unsupported LUT compute groups, threads, or resource registers".into());
    }
    image_range(srt_va(request), SRT_BYTES as u64, CACHED_DATA_ALIGNMENT)?;
    Ok(())
}

fn srt_va(request: &Request) -> u64 {
    u64::from(request.user_data[2]) | u64::from(request.user_data[3]) << 32
}

fn check_span_address(span: GuestSpan<'_>, expected: u64) -> Result<(), String> {
    if span.guest_va != expected || span.access != Access::ReadOnly {
        return Err(format!(
            "LUT capture must be read-only and match expected guest address {expected:#x}"
        ));
    }
    Ok(())
}

fn checked_span(
    span: GuestSpan<'_>,
    expected: u64,
    bytes: usize,
    alignment: u64,
) -> Result<Range<u64>, String> {
    check_span_address(span, expected)?;
    if span.bytes.len() != bytes {
        return Err(format!(
            "LUT span at {expected:#x} requires {bytes} captured bytes"
        ));
    }
    image_range(expected, bytes as u64, alignment)
}

fn image_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if address == 0 || bytes == 0 || !address.is_multiple_of(alignment) {
        return Err("invalid or unaligned LUT GPU address".into());
    }
    let end = address
        .checked_add(bytes)
        .filter(|&end| end <= GUEST_VA_LIMIT)
        .ok_or("LUT range exceeds the 48-bit GPU address space")?;
    Ok(address..end)
}

fn overlaps(left: &Range<u64>, right: &Range<u64>) -> bool {
    left.start < right.end && right.start < left.end
}

fn texture_plan(request: &Request, inputs: &Inputs<'_>) -> Result<TexturePlan, String> {
    let root = checked_span(
        inputs.srt,
        srt_va(request),
        SRT_BYTES,
        CACHED_DATA_ALIGNMENT,
    )?;
    let read_u64 =
        |offset: usize| u64::from_le_bytes(inputs.srt.bytes[offset..][..8].try_into().unwrap());
    let ptr_40 = read_u64(0x40);
    let ptr_48_base = read_u64(0x48);
    // The window is addressed relative to the original aligned base.
    image_range(
        ptr_48_base,
        CONSTANTS_48_OFFSET + CONSTANTS_48_BYTES as u64,
        CACHED_DATA_ALIGNMENT,
    )?;
    let ranges = [
        root,
        checked_span(
            inputs.constants[0],
            ptr_40,
            CONSTANTS_40_BYTES,
            CACHED_DATA_ALIGNMENT,
        )?,
        checked_span(
            inputs.constants[1],
            ptr_48_base + CONSTANTS_48_OFFSET,
            CONSTANTS_48_BYTES,
            CACHED_DATA_ALIGNMENT,
        )?,
    ];

    let read_t = |offset: usize| {
        TSharp(std::array::from_fn(|i| {
            u32::from_le_bytes(inputs.srt.bytes[offset + i * 4..][..4].try_into().unwrap())
        }))
    };
    let input = ImagePlan::new(read_t(0), false)?;
    let output = ImagePlan::new(read_t(0x20), true)?;
    let input_range = input.guest_va..input.guest_va + input.guest.total_size;
    let output_range = output.guest_va..output.guest_va + output.guest.total_size;
    if overlaps(&input_range, &output_range)
        || ranges.iter().any(|range| overlaps(range, &output_range))
    {
        return Err("LUT writeback aliases a shader input".into());
    }
    let input_native = match inputs.input_image {
        ImageBytes::GuestTiled(source) => input.upload_tiled(source)?,
        ImageBytes::Packed(_) if input.t.format() == RGBA8_UNORM => {
            return Err("LUT RGBA8 source needs its original guest tile".into());
        }
        ImageBytes::Packed(source) => input.upload_packed(source)?,
    };
    let output_native = output.upload_tiled(inputs.output_before)?;
    Ok(TexturePlan {
        input,
        output,
        input_native,
        output_native,
    })
}

/// Checks the launch and captured tables and verifies that all input texels can be materialized.
pub fn validate_inputs(request: &Request, inputs: &Inputs<'_>) -> Result<(), String> {
    check_launch(request)?;
    texture_plan(request, inputs).map(|_| ())
}

/// Runs exactly the audited LUT compute shader on the Raphael compute ring. Any timeout or
/// device error keeps the BOs pinned by the AMD runtime until their fence can retire.
pub fn execute<'d>(
    device: &'d Device,
    context: &Context<'_>,
    request: &Request,
    words: &[u32],
    inputs: &Inputs<'_>,
) -> Result<Output<'d>, String> {
    validate_shader(request, words)?;
    let plan = texture_plan(request, inputs)?;
    // The digest check above admits exactly one immutable program.
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    let lowered = LOWERED
        .get_or_init(|| {
            let lowered = rdna2::lower(words)?;
            rdna2::verify(words, &lowered)?;
            if lowered.mads != 698 || lowered.vgprs != 29 || lowered.image_sample_adjustments != 0 {
                return Err("LUT compute shader lowering differs from the verified program".into());
            }
            Ok(lowered)
        })
        .as_ref()
        .map_err(Clone::clone)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let scalar_tables = GuestResources::bind(device, &inputs.constants)?;
    let mut input = device.alloc(plan.input.native.total_size, DOMAIN_GTT)?;
    input.try_bytes()?[..plan.input_native.len()].copy_from_slice(&plan.input_native);
    let mut output = device.alloc(plan.output.native.total_size, DOMAIN_GTT)?;
    output.try_bytes()?[..plan.output_native.len()].copy_from_slice(&plan.output_native);
    let input_descriptor = plan.input.native_descriptor(input.va, input.size)?;
    let native_descriptor = plan.output.native_descriptor(output.va, output.size)?;

    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    let mut srt = [0u8; SRT_BYTES];
    srt.copy_from_slice(inputs.srt.bytes);
    for (dst, word) in srt[..0x40]
        .chunks_exact_mut(4)
        .zip(input_descriptor.into_iter().chain(native_descriptor))
    {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    root.try_bytes()?[..SRT_BYTES].copy_from_slice(&srt);

    let mut code = device.alloc((lowered.code.len() * 4 + 256) as u64, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let [user0, user1, _, _] = request.user_data;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: (request.rsrc1 & !0x3ff) | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![user0, user1, root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut references = vec![&ib, &code, &root, &input, &output];
    references.extend(scalar_tables.buffers());
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &references, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "LUT compute did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    drop(references);

    let native_bytes = output.try_bytes()?[..plan.output.native.total_size as usize].to_vec();
    let guest_bytes = plan
        .output
        .writeback(&native_bytes, inputs.output_before.bytes)?;
    Ok(Output {
        guest_va: plan.output.guest_va,
        guest_descriptor: plan.output.t.0,
        guest_bytes,
        native_descriptor,
        native_surface: plan.output.native.surface,
        native_bytes,
        buffer: output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: u64 = 0x12_0000;
    const TABLE40: u64 = 0x13_0000;
    const TABLE48: u64 = 0x14_0000;
    const IMAGE_IN: u64 = 0x15_0000;
    const IMAGE_OUT: u64 = 0x16_0000;
    const REQUEST: Request = Request {
        groups: GROUPS,
        threads: THREADS,
        initiator: INITIATOR,
        rsrc1: RSRC1,
        rsrc2: RSRC2,
        rsrc3: RSRC3,
        user_data: [0, 0, SRT as u32, 0],
    };

    fn image(address: u64, extent: [u32; 3], mode: u32, format: u32, ty: u32) -> [u32; 8] {
        let [width, height, depth] = extent.map(|x| x - 1);
        [
            (address >> 8) as u32,
            (address >> 40) as u32 | format << 20 | (width & 3) << 30,
            (width >> 2) | height << 14,
            0xfac | mode << 20 | ty << 28,
            depth,
            0,
            0,
            0,
        ]
    }

    fn read_only(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    struct Fixture {
        srt: [u8; SRT_BYTES],
        constants40: [u8; CONSTANTS_40_BYTES],
        constants48: [u8; CONSTANTS_48_BYTES],
        input: [u8; 2 * 2 * 16],
        output: Vec<u8>,
    }

    impl Fixture {
        fn new() -> Self {
            let input = image(IMAGE_IN, INPUT_EXTENT, tile::LINEAR, INPUT_FORMAT, 9);
            let output = image(IMAGE_OUT, OUTPUT_EXTENT, tile::S_4KB, OUTPUT_FORMAT, 10);
            let mut srt = [0; SRT_BYTES];
            for (dst, word) in srt[..0x40]
                .chunks_exact_mut(4)
                .zip(input.into_iter().chain(output))
            {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            srt[0x40..0x48].copy_from_slice(&TABLE40.to_le_bytes());
            srt[0x48..].copy_from_slice(&TABLE48.to_le_bytes());
            let size = ImagePlan::new(TSharp(output), true)
                .unwrap()
                .guest
                .total_size;
            Self {
                srt,
                constants40: [1; CONSTANTS_40_BYTES],
                constants48: [2; CONSTANTS_48_BYTES],
                input: [3; 2 * 2 * 16],
                output: vec![0x5a; size as usize],
            }
        }

        fn inputs(&self) -> Inputs<'_> {
            Inputs {
                srt: read_only(SRT, &self.srt),
                constants: [
                    read_only(TABLE40, &self.constants40),
                    read_only(TABLE48 + CONSTANTS_48_OFFSET, &self.constants48),
                ],
                input_image: ImageBytes::Packed(read_only(IMAGE_IN, &self.input)),
                output_before: read_only(IMAGE_OUT, &self.output),
            }
        }
    }

    #[test]
    fn linear_plan_preserves_descriptor_shape_and_tiled_writeback_padding() {
        let fixture = Fixture::new();
        let plan = texture_plan(&REQUEST, &fixture.inputs()).unwrap();
        const NATIVE_OUTPUT: u64 = 512 * 33 * 33;
        assert_eq!(plan.input_native.len(), 2 * 256);
        assert_eq!(plan.output_native.len(), NATIVE_OUTPUT as usize);
        let native = TSharp(
            plan.output
                .native_descriptor(0x18_0000, NATIVE_OUTPUT)
                .unwrap(),
        );
        assert_eq!(native.base_field(), 0x18_0000);
        assert_eq!(
            (
                native.format(),
                native.width(),
                native.height(),
                native.depth()
            ),
            (OUTPUT_FORMAT, 33, 33, 32)
        );
        assert_eq!(native.tile_mode(), tile::LINEAR);
        assert_eq!(native.0[2] >> 31, 1);
        assert!(
            plan.output
                .native_descriptor(0x18_0001, NATIVE_OUTPUT)
                .is_err()
        );
        assert!(
            plan.output
                .native_descriptor(0x18_0000, NATIVE_OUTPUT - 1)
                .is_err()
        );

        let mut native_bytes = plan.output_native;
        native_bytes[..8].fill(0xaa);
        let after = plan
            .output
            .writeback(&native_bytes, &fixture.output)
            .unwrap();
        let offset = plan.output.guest.offset(0, 0, 0, 0) as usize;
        let mut expected = fixture.output;
        expected[offset..offset + 8].fill(0xaa);
        assert_eq!(after, expected);
    }

    #[test]
    fn rejects_wrong_shader_inputs_before_execution() {
        assert!(
            validate_shader(&REQUEST, &[0; SHADER_DWORDS])
                .unwrap_err()
                .contains("audited capture")
        );
        assert!(
            validate_shader(
                &Request {
                    initiator: 0x61,
                    ..REQUEST
                },
                &[]
            )
            .unwrap_err()
            .contains("resource registers")
        );
        let fixture = Fixture::new();
        let mut bad = fixture.inputs();
        bad.constants[1].guest_va -= CONSTANTS_48_OFFSET;
        assert!(texture_plan(&REQUEST, &bad).is_err());
        let mut bad = fixture.inputs();
        bad.output_before.bytes = &[];
        assert!(texture_plan(&REQUEST, &bad).is_err());

        let mut aliased = Fixture::new();
        aliased.srt[0x20..0x24].copy_from_slice(&((IMAGE_IN >> 8) as u32).to_le_bytes());
        assert!(
            texture_plan(&REQUEST, &aliased.inputs())
                .err()
                .unwrap()
                .contains("aliases")
        );
    }

    #[test]
    fn refuses_unresolved_dcc_or_multilevel_source() {
        let mut fixture = Fixture::new();
        fixture.srt[24..28].copy_from_slice(&(1u32 << 21).to_le_bytes());
        assert!(
            texture_plan(&REQUEST, &fixture.inputs())
                .err()
                .unwrap()
                .contains("DCC")
        );
        let mut fixture = Fixture::new();
        fixture.srt[12 + 2] |= 1;
        assert!(texture_plan(&REQUEST, &fixture.inputs()).is_err());
    }

    #[test]
    fn tiled_rgba8_source_rebinds_the_original_texel() {
        let mut fixture = Fixture::new();
        let descriptor = [((IMAGE_IN >> 8) as u32)]
            .into_iter()
            .chain(TILED_SOURCE_WORDS);
        for (bytes, word) in fixture.srt.chunks_exact_mut(4).zip(descriptor) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }

        let mut source = [0x5a; TILED_SOURCE_BYTES];
        let texel = [0xaf, 0x80, 0x01, 0xff];
        source[..4].copy_from_slice(&texel);
        let mut inputs = fixture.inputs();
        inputs.input_image = ImageBytes::GuestTiled(read_only(IMAGE_IN, &source));
        let plan = texture_plan(&REQUEST, &inputs).unwrap();
        let native = TSharp(plan.input.native_descriptor(0x18_0000, 256).unwrap());
        assert_eq!(
            (
                native.format(),
                native.width(),
                native.height(),
                native.dst_sel()
            ),
            (RGBA8_UNORM, 1, 1, 0xfac)
        );
        assert_eq!(native.tile_mode(), tile::LINEAR);
        assert_eq!(plan.input_native.len(), 256);
        assert_eq!(plan.input_native[..4], texel);
        assert!(plan.input_native[4..].iter().all(|&byte| byte == 0));

        inputs.input_image = ImageBytes::GuestTiled(read_only(IMAGE_IN, &source[..4095]));
        assert!(texture_plan(&REQUEST, &inputs).is_err());
        inputs.input_image = ImageBytes::Packed(read_only(IMAGE_IN, &source[..4]));
        assert!(texture_plan(&REQUEST, &inputs).is_err());
        assert!(
            ImagePlan::new(
                TSharp(image(IMAGE_IN, [1, 1, 1], tile::LINEAR, RGBA8_UNORM, 9)),
                false,
            )
            .is_err()
        );
    }
}
