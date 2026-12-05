//! Audited guest compute diagnostic. Accepts the fixture's PS5 shader and packet state and runs
//! its desktop lowering on gfx1036. The shader can access only the supplied private output page.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::gfx;
use crate::isa::rdna2;
use crate::pm4;
use std::time::Duration;

pub const FILL_THREADS: [u32; 3] = [64, 1, 1];
pub const FILL_MAX_GROUPS: u32 = 16;
pub const FILL_MAX_OUTPUT_DWORDS: usize = FILL_THREADS[0] as usize * FILL_MAX_GROUPS as usize;
pub const FILL_OUTPUT_GUEST_VA: u64 = 0x0002_0000_0000;
pub const FILL_INITIATOR: u32 =
    pm4::INIT_COMPUTE_SHADER_EN | pm4::INIT_FORCE_START_AT_000 | pm4::INIT_ORDER_MODE;
pub const FILL_RSRC1: u32 = 0x40ac_0000;
pub const FILL_RSRC2: u32 = 0x84;
pub const FILL_RSRC3: u32 = 0;
const TIMEOUT: Duration = Duration::from_secs(2);
const SENTINEL: u32 = 0x8e71_f0ff;

/// Wave64 GFX1010 instructions assembled with LLVM 21. s[0:1] is the fixed guest output VA,
/// s2 is TGID_X and v0 is TID_X. Each lane writes out[64*TGID_X+TID_X] = 3*i + 7.
/// FP32 represents the multiplication and addition exactly over this diagnostic's output range.
pub const FILL_SHADER: &[u32] = &[
    0x8f03_8602, // s_lshl_b32 s3, s2, 6
    0x4a02_0003, // v_add_nc_u32_e32 v1, s3, v0
    0x3404_0282, // v_lshlrev_b32_e32 v2, 2, v1
    0x7e02_0d01, // v_cvt_f32_u32_e32 v1, v1
    0x7e06_02ff,
    0x40e0_0000, // v_mov_b32_e32 v3, 7.0
    0xd541_0003,
    0x040d_ff01,
    0x4040_0000, // v_mad_f32 v3, v1, 3.0, v3
    0x7e06_0f03, // v_cvt_u32_f32_e32 v3, v3
    0xdc70_8000,
    0x0000_0302, // global_store_dword v2, v3, s[0:1]
    0xbbfd_0000, // s_waitcnt_vscnt null, 0
    0xbf81_0000, // s_endpgm
];

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub output_guest_va: u64,
}

/// Validates the decoded guest registers and exact shader words without opening a GPU.
/// Returns the number of output dwords that the caller must accommodate.
pub fn validate_fill(request: &Request, words: &[u32]) -> Result<usize, String> {
    if words != FILL_SHADER {
        return Err("guest compute shader differs from the audited fill shader".into());
    }
    let [groups_x, groups_y, groups_z] = request.groups;
    if !(1..=FILL_MAX_GROUPS).contains(&groups_x) || [groups_y, groups_z] != [1, 1] {
        return Err(format!(
            "guest fill requires 1..={FILL_MAX_GROUPS} groups in X and one in Y/Z"
        ));
    }
    if request.threads != FILL_THREADS {
        return Err(format!(
            "guest fill requires thread dimensions {FILL_THREADS:?}"
        ));
    }
    if request.initiator != FILL_INITIATOR {
        return Err(format!("guest fill requires initiator {FILL_INITIATOR:#x}"));
    }
    if [request.rsrc1, request.rsrc2, request.rsrc3] != [FILL_RSRC1, FILL_RSRC2, FILL_RSRC3] {
        return Err(
            "guest fill requires the exact VGPR, wave64, SGPR and workgroup register state".into(),
        );
    }
    if request.output_guest_va != FILL_OUTPUT_GUEST_VA {
        return Err(format!(
            "guest fill requires output at guest VA {FILL_OUTPUT_GUEST_VA:#x}"
        ));
    }
    Ok((groups_x * FILL_THREADS[0]) as usize)
}

/// Runs the audited shader on the Raphael compute ring, then checks each result and any suffix
/// of its fixed output page before returning. Callers must coordinate use of the GPU.
pub fn execute_fill(device: &Device, request: &Request, words: &[u32]) -> Result<Vec<u32>, String> {
    let output_dwords = validate_fill(request, words)?;
    let lowered = rdna2::lower(words)?;
    rdna2::verify(words, &lowered)?;
    if lowered.mads != 1 || lowered.vgprs != 5 {
        return Err("guest fill lowering has unexpected MAD or VGPR counts".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut output = device.alloc_at(
        (FILL_MAX_OUTPUT_DWORDS * size_of::<u32>()) as u64,
        DOMAIN_GTT,
        Some(request.output_guest_va),
    )?;
    output.dwords().fill(SENTINEL);
    // Leave padding after the terminating instruction for CP prefetch.
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.dwords()[..lowered.code.len()].copy_from_slice(&lowered.code);

    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: pm4::rsrc1(lowered.vgprs, false),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![
            request.output_guest_va as u32,
            (request.output_guest_va >> 32) as u32,
        ],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.dwords()[..stream.dw.len()].copy_from_slice(&stream.dw);

    let context = device.context()?;
    let completion =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &[&ib, &code, &output], TIMEOUT)?;
    let reset = context.query_reset_flags()?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "guest fill did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }

    let (words, suffix) = output.dwords().split_at(output_dwords);
    for (index, &actual) in words.iter().enumerate() {
        let expected = 3 * index as u32 + 7;
        if actual != expected {
            return Err(format!(
                "guest fill word {index} is {actual:#x}, expected {expected:#x}"
            ));
        }
    }
    if suffix.iter().any(|&word| word != SENTINEL) {
        return Err("guest fill modified the unused portion of the output page".into());
    }
    Ok(words.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: Request = Request {
        groups: [FILL_MAX_GROUPS, 1, 1],
        threads: FILL_THREADS,
        initiator: FILL_INITIATOR,
        rsrc1: FILL_RSRC1,
        rsrc2: FILL_RSRC2,
        rsrc3: FILL_RSRC3,
        output_guest_va: FILL_OUTPUT_GUEST_VA,
    };

    #[test]
    fn fixture_uses_exact_registers_and_expands_mad() {
        assert_eq!(FILL_RSRC1, pm4::rsrc1(4, false));
        assert_eq!(FILL_RSRC2, pm4::rsrc2(2, [true, false, false], 0));
        assert_eq!(
            validate_fill(&REQUEST, FILL_SHADER).unwrap(),
            FILL_MAX_OUTPUT_DWORDS
        );
        let lowered = rdna2::lower(FILL_SHADER).unwrap();
        rdna2::verify(FILL_SHADER, &lowered).unwrap();
        assert_eq!((lowered.mads, lowered.vgprs), (1, 5));
        assert_eq!(pm4::rsrc1(lowered.vgprs, false), 0x40ac_0001);

        // LLVM 21 gfx1036 output for the separate multiply and add.
        let mut expected = FILL_SHADER.to_vec();
        expected.splice(
            6..9,
            [
                0xd508_0004,
                0x0001_ff01,
                0x4040_0000, // v_mul_f32_e64 v4, v1, 3.0
                0xd503_0003,
                0x0002_0704, // v_add_f32_e64 v3, v4, v3
            ],
        );
        assert_eq!(&lowered.code[..expected.len()], expected);
    }

    #[test]
    fn rejected_requests_cannot_reach_submission() {
        let bad_requests = [
            Request {
                groups: [0, 1, 1],
                ..REQUEST
            },
            Request {
                groups: [FILL_MAX_GROUPS + 1, 1, 1],
                ..REQUEST
            },
            Request {
                groups: [1, 2, 1],
                ..REQUEST
            },
            Request {
                threads: [32, 1, 1],
                ..REQUEST
            },
            Request {
                initiator: FILL_INITIATOR | pm4::INIT_CS_W32_EN,
                ..REQUEST
            },
            Request {
                rsrc1: FILL_RSRC1 ^ 1,
                ..REQUEST
            },
            Request {
                rsrc2: FILL_RSRC2 | 1,
                ..REQUEST
            },
            Request {
                rsrc3: 1,
                ..REQUEST
            },
            Request {
                output_guest_va: FILL_OUTPUT_GUEST_VA + 4,
                ..REQUEST
            },
        ];
        for request in bad_requests {
            assert!(validate_fill(&request, FILL_SHADER).is_err(), "{request:?}");
        }
        let mut bad_shader = FILL_SHADER.to_vec();
        bad_shader[0] ^= 1;
        assert!(validate_fill(&REQUEST, &bad_shader).is_err());
        assert!(validate_fill(&REQUEST, &FILL_SHADER[..13]).is_err());
    }
}
