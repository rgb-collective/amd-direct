//! Native replay for two audited wave64 curve generators with one linear R32F output.

use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_lut::Request;
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const GROUPS: [u32; 3] = [32, 1, 1];
pub const THREADS: [u32; 3] = [128, 1, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC1: u32 = 0x402c_0082;
pub const RSRC2: u32 = 0x88;
pub const RSRC3: u32 = 0;
pub const SRT_BYTES: usize = 0x38;
pub const CONSTANTS_BYTES: usize = 0x10;
pub const OUTPUT_BYTES: usize = WIDTH * size_of::<f32>();
const WIDTH: usize = 4096;
const COEFFICIENT_STRIDE: u32 = 32;
const COEFFICIENT_FLAGS: u32 = 0x0000_5204;
const VA_LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

// Match the entire captured image view with the base address omitted.
const OUTPUT_VIEW: [u32; 7] = [0xc160_0000, 0x3ff, 0x8000_0204, 0, 0x0070_0000, 0, 0];

struct Profile {
    dwords: usize,
    digest: [u8; 32],
    records: u32,
}

const PROFILES: [Profile; 2] = [
    Profile {
        dwords: 560,
        digest: [
            0x4a, 0x01, 0x65, 0x24, 0x0b, 0x53, 0x6f, 0x3c, 0x4d, 0x52, 0xc4, 0x41, 0x36, 0x5f,
            0xc2, 0x55, 0xea, 0x73, 0x91, 0x84, 0xe0, 0xfc, 0xe2, 0xcb, 0x81, 0x47, 0x77, 0x3b,
            0x00, 0x1a, 0x7a, 0x6d,
        ],
        records: 2,
    },
    Profile {
        dwords: 832,
        digest: [
            0x3f, 0xf1, 0x43, 0x64, 0x96, 0x92, 0xcf, 0xea, 0x9c, 0x54, 0x1f, 0x0c, 0xfc, 0x7c,
            0x77, 0x3b, 0xd9, 0x21, 0xe5, 0x29, 0x74, 0x1f, 0xce, 0xfb, 0xc4, 0x19, 0x06, 0xdd,
            0x86, 0x0f, 0x48, 0x50,
        ],
        records: 3,
    },
];

pub struct Inputs<'a> {
    /// 56 bytes at s[2:3]: coefficient V#, output T#, and scalar constants pointer.
    pub srt: GuestSpan<'a>,
    pub coefficients: GuestSpan<'a>,
    pub constants: GuestSpan<'a>,
    /// Complete original guest image storage, including any texels beyond the active count.
    pub output_before: GuestSpan<'a>,
}

struct Plan {
    root: [u32; SRT_BYTES / size_of::<u32>()],
    active_bytes: usize,
}

fn check_launch(request: &Request) -> Result<(), String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("unsupported curve compute groups, threads, or resource registers".into());
    }
    Ok(())
}

fn profile(words: &[u32]) -> Result<&'static Profile, String> {
    let profile = PROFILES
        .iter()
        .find(|profile| profile.dwords == words.len())
        .ok_or("curve shader length does not match a measured program")?;
    let mut digest = Sha256::new();
    for word in words {
        digest.update(word.to_le_bytes());
    }
    if digest.finalize().as_slice() != profile.digest {
        return Err("curve shader does not match the measured program digest".into());
    }
    Ok(profile)
}

fn lower(words: &[u32]) -> Result<rdna2::Lowered, String> {
    let lowered = rdna2::lower(words)?;
    rdna2::verify(words, &lowered)?;
    if lowered.vgprs == 0 || lowered.vgprs > 256 || lowered.image_sample_adjustments != 0 {
        return Err("curve shader lowering has an unexpected resource requirement".into());
    }
    Ok(lowered)
}

/// Validates the launch and exact program, including availability of its desktop lowering.
pub fn validate_shader(request: &Request, words: &[u32]) -> Result<(), String> {
    check_launch(request)?;
    profile(words)?;
    lower(words).map(|_| ())
}

fn address(low: u32, high: u32) -> u64 {
    u64::from(low) | u64::from(high) << 32
}

fn range(address: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(bytes as u64)
        .filter(|&end| end <= VA_LIMIT);
    match end {
        Some(end) if address != 0 && address.is_multiple_of(alignment) => Ok(address..end),
        _ => Err(format!(
            "curve range {address:#x}+{bytes:#x} has invalid address or alignment"
        )),
    }
}

fn check_span(
    span: GuestSpan<'_>,
    expected: u64,
    bytes: usize,
    alignment: u64,
) -> Result<Range<u64>, String> {
    if span.access != Access::ReadOnly || span.guest_va != expected || span.bytes.len() != bytes {
        return Err(format!(
            "curve snapshot requires {bytes} read-only bytes at {expected:#x}"
        ));
    }
    range(expected, bytes, alignment)
}

fn read_word(bytes: &[u8], index: usize) -> u32 {
    let start = index * size_of::<u32>();
    u32::from_le_bytes(bytes[start..][..size_of::<u32>()].try_into().unwrap())
}

fn plan(request: &Request, profile: &Profile, inputs: &Inputs<'_>) -> Result<Plan, String> {
    let srt_va = address(request.user_data[2], request.user_data[3]);
    let srt = check_span(inputs.srt, srt_va, SRT_BYTES, 8)?;
    let root: [u32; 14] = std::array::from_fn(|i| read_word(inputs.srt.bytes, i));
    if root[1] >> 16 != COEFFICIENT_STRIDE || root[2..4] != [profile.records, COEFFICIENT_FLAGS] {
        return Err("curve coefficients do not have the measured inline V# layout".into());
    }
    let coefficients = check_span(
        inputs.coefficients,
        address(root[0], root[1] & 0xffff),
        (COEFFICIENT_STRIDE * profile.records) as usize,
        16,
    )?;
    let constants = check_span(
        inputs.constants,
        address(root[12], root[13]),
        CONSTANTS_BYTES,
        8,
    )?;
    let active = read_word(inputs.constants.bytes, 1) as usize;
    if active > WIDTH {
        return Err("curve active texel count exceeds its 4096 lanes".into());
    }
    let output_desc = TSharp(root[4..12].try_into().unwrap());
    if output_desc.0[1] & !0xff != OUTPUT_VIEW[0] || output_desc.0[2..] != OUTPUT_VIEW[1..] {
        return Err("curve output requires the measured 4096×1 linear R32F image".into());
    }
    let output = check_span(
        inputs.output_before,
        output_desc.base_field(),
        OUTPUT_BYTES,
        256,
    )?;
    if [srt, coefficients, constants]
        .iter()
        .any(|input| output.start < input.end && input.start < output.end)
    {
        return Err("curve output aliases a captured shader input".into());
    }
    Ok(Plan {
        root,
        active_bytes: active * size_of::<f32>(),
    })
}

/// Checks the resource snapshots for the selected measured shader without accessing a GPU.
pub fn validate_inputs(
    request: &Request,
    words: &[u32],
    inputs: &Inputs<'_>,
) -> Result<(), String> {
    check_launch(request)?;
    plan(request, profile(words)?, inputs).map(|_| ())
}

impl Plan {
    fn native_root(
        &self,
        coefficients: &Buffer<'_>,
        constants: &Buffer<'_>,
        output: &Buffer<'_>,
    ) -> Result<[u32; 14], String> {
        let mut root = self.root;
        for (buffer, bytes, alignment) in [
            (coefficients, (COEFFICIENT_STRIDE * root[2]) as usize, 16),
            (constants, CONSTANTS_BYTES, 8),
            (output, OUTPUT_BYTES, 256),
        ] {
            range(buffer.va, bytes, alignment)?;
            if buffer.size < bytes as u64 {
                return Err("curve native BO is smaller than its shader range".into());
            }
        }
        root[0] = coefficients.va as u32;
        root[1] = root[1] & !0xffff | (coefficients.va >> 32) as u32;
        let texture = TSharp(root[4..12].try_into().unwrap());
        let mut native = texture.retargeted(output.va, tile::LINEAR).0;
        native[2] |= 1 << 31; // GFX10 RESOURCE_LEVEL
        native[5] = 4 << 20; // PERF_MOD
        root[4..12].copy_from_slice(&native);
        root[12] = constants.va as u32;
        root[13] = (constants.va >> 32) as u32;
        Ok(root)
    }
}

fn checked_output(before: &[u8], after: &[u8], active_bytes: usize) -> Result<Vec<u8>, String> {
    if after[active_bytes..] != before[active_bytes..] {
        return Err("curve shader modified inactive output storage".into());
    }
    Ok(after.to_vec())
}

/// Executes the verified shader on Raphael and returns the complete guest output allocation.
/// The context retains all submission BOs until the fence retires, including on timeout.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    request: &Request,
    words: &[u32],
    inputs: &Inputs<'_>,
) -> Result<Vec<u8>, String> {
    check_launch(request)?;
    let plan = plan(request, profile(words)?, inputs)?;
    let lowered = lower(words)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut coefficients = device.alloc(inputs.coefficients.bytes.len() as u64, DOMAIN_GTT)?;
    coefficients.try_bytes()?[..inputs.coefficients.bytes.len()]
        .copy_from_slice(inputs.coefficients.bytes);
    let mut constants = device.alloc(CONSTANTS_BYTES as u64, DOMAIN_GTT)?;
    constants.try_bytes()?[..CONSTANTS_BYTES].copy_from_slice(inputs.constants.bytes);
    let mut output = device.alloc(OUTPUT_BYTES as u64, DOMAIN_GTT)?;
    output.try_bytes()?[..OUTPUT_BYTES].copy_from_slice(inputs.output_before.bytes);
    let native_root = plan.native_root(&coefficients, &constants, &output)?;
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    root.try_dwords()?[..native_root.len()].copy_from_slice(&native_root);
    let mut code = device.alloc((lowered.code.len() * 4 + 256) as u64, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);

    let [user0, user1, _, _] = request.user_data;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: (RSRC1 & !0x3ff) | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: RSRC2,
        rsrc3: RSRC3,
        threads: THREADS,
        groups: GROUPS,
        user_data: vec![user0, user1, root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &coefficients, &constants, &output],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "curve compute did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    checked_output(
        inputs.output_before.bytes,
        &output.try_bytes()?[..OUTPUT_BYTES],
        plan.active_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: u64 = 0x10000;
    const COEFFICIENTS: u64 = 0x10040;
    const CONSTANTS: u64 = 0x100a0;
    const OUTPUT: u64 = 0x12000;
    const REQUEST: Request = Request {
        groups: GROUPS,
        threads: THREADS,
        initiator: INITIATOR,
        rsrc1: RSRC1,
        rsrc2: RSRC2,
        rsrc3: RSRC3,
        user_data: [0, 0, SRT as u32, 0],
    };

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    fn srt() -> Vec<u8> {
        [
            COEFFICIENTS as u32,
            COEFFICIENT_STRIDE << 16,
            2,
            COEFFICIENT_FLAGS,
            (OUTPUT >> 8) as u32,
        ]
        .into_iter()
        .chain(OUTPUT_VIEW)
        .chain([CONSTANTS as u32, 0])
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    #[test]
    fn checked_ranges_and_active_lane_count_match_the_shader() {
        let root = srt();
        let coefficients = [0; 64];
        let constants: Vec<_> = [0, 123u32, 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let output = vec![0x61; OUTPUT_BYTES];
        let mut inputs = Inputs {
            srt: span(SRT, &root),
            coefficients: span(COEFFICIENTS, &coefficients),
            constants: span(CONSTANTS, &constants),
            output_before: span(OUTPUT, &output),
        };
        let measured = &PROFILES[0];
        assert_eq!(
            plan(&REQUEST, measured, &inputs).unwrap().active_bytes,
            123 * 4
        );
        assert!(plan(&REQUEST, &PROFILES[1], &inputs).is_err());
        assert!(validate_shader(&REQUEST, &[0; 560]).is_err());
        assert!(
            check_launch(&Request {
                groups: [33, 1, 1],
                ..REQUEST
            })
            .is_err()
        );

        let mut compressed = root.clone();
        compressed[(4 + 6) * 4 + 2] |= 1 << 5;
        inputs.srt = span(SRT, &compressed);
        assert!(plan(&REQUEST, measured, &inputs).is_err());
        inputs.srt = span(SRT, &root);
        inputs.output_before = span(OUTPUT, &output[..OUTPUT_BYTES - 1]);
        assert!(plan(&REQUEST, measured, &inputs).is_err());
        inputs.output_before = span(OUTPUT, &output);
        let mut too_many = constants.clone();
        too_many[4..8].copy_from_slice(&4097u32.to_le_bytes());
        inputs.constants = span(CONSTANTS, &too_many);
        assert!(plan(&REQUEST, measured, &inputs).is_err());
    }

    #[test]
    fn inactive_output_must_match_the_original_storage() {
        let before = [0x93; 32];
        let mut after = before;
        after[..8].fill(0x51);
        assert_eq!(checked_output(&before, &after, 8).unwrap(), after);
        after[8] ^= 1;
        assert!(checked_output(&before, &after, 8).is_err());
    }

    #[test]
    #[ignore = "requires the private game curve captures"]
    fn measured_captures_validate_and_lower() {
        let path =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_CURVE_CAPTURE_DIR").unwrap());
        let entries: Vec<_> = std::fs::read_dir(path)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        for shader in ["CS_af4a688f1851a255.bin", "CS_820a1ab8545fe0cc.bin"] {
            let capture = entries
                .iter()
                .find(|entry| entry.join(shader).exists())
                .unwrap();
            let read = |name| std::fs::read(capture.join(name)).unwrap();
            let words: Vec<_> = read(shader)
                .chunks_exact(4)
                .map(|word| read_word(word, 0))
                .collect();
            let manifest = std::fs::read_to_string(capture.join("manifest.txt")).unwrap();
            let output = read("output-before.storage.bin");
            let root = read("cs-srt.bin");
            let coefficients = read("coefficients.bin");
            let constants = read("cs-constants-0000-0010.bin");
            let root_va = manifest
                .lines()
                .find_map(|line| line.strip_prefix("cs-srt.bin VA 0x"))
                .unwrap();
            let root_va =
                u64::from_str_radix(root_va.split_whitespace().next().unwrap(), 16).unwrap();
            let words_at = |index| read_word(&root, index);
            let texture = TSharp(std::array::from_fn(|i| words_at(4 + i)));
            let request = Request {
                user_data: [0, 0, root_va as u32, (root_va >> 32) as u32],
                ..REQUEST
            };
            let inputs = Inputs {
                srt: span(root_va, &root),
                coefficients: span(address(words_at(0), words_at(1) & 0xffff), &coefficients),
                constants: span(address(words_at(12), words_at(13)), &constants),
                output_before: span(texture.base_field(), &output),
            };
            validate_inputs(&request, &words, &inputs).unwrap();
            validate_shader(&request, &words).unwrap_or_else(|error| panic!("{shader}: {error}"));
        }
    }
}
