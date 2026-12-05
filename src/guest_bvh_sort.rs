//! 01C4 bitonic passes over ordered D53E Morton records.

use crate::{
    amdgpu::{Buffer, Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_bvh_bounds::{MAX_TRIANGLES, Request, morton},
    isa::rdna2,
    pm4,
};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, time::Duration};

pub const SHADER_DWORDS: usize = 204;
pub const RECORD_BYTES: usize = morton::RECORD_BYTES;
pub const MAX_RECORDS: u32 = morton::MAX_WORK_TRIANGLES;

const RETAIL_DWORDS: usize = 174;
const NATIVE_DWORDS: usize = 190;
const NATIVE_VGPRS: u32 = 18;
const SOURCE_SHA: &str = "7a21bcfed0e49c04bc8296a18e2a9f0a23ac6209467c7deccc57fa1adcd98db1";
const NATIVE_SHA: &str = "a3087dbc525569daadf4e76fc7a8605363d7b9253410241c53b91ea07114b668";
const GROUP_ROWS: u32 = 128;
// The original completion pass starts at P/GROUP_ROWS, within 64 comparators.
const MAX_MERGE_RUN: u32 = GROUP_ROWS * (GROUP_ROWS / 2);
const PAGE_BYTES: usize = 4096;
const VA_LIMIT: u64 = 1 << 48;
const RECORD_MASK: u32 = 0x3fff_ffff;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);
const COMPARE_SHA: &str = "c4ebd0a39928f843a3b6f9d883f5fbfef39016fa43dcabc55c388ccd8d1aab05";
// Wave32, 21 VGPRs, the kernarg in s[0:1], workgroup X in s2 and local lane in v0.
const COMPARE_RSRC1: u32 = 0x40af_0002;
const COMPARE_RSRC2: u32 = 0x0000_1384;

type Record = [u32; 4];

pub struct Plan {
    request: Request,
    address: u64,
    before: Vec<u8>,
    ordered_run: Option<usize>,
}

impl Plan {
    pub fn output_guest_va(&self) -> u64 {
        self.address
    }

    pub fn output_bytes(&self) -> usize {
        self.before.len()
    }
}

fn digest(words: &[u32]) -> String {
    let mut sha = Sha256::new();
    for word in words {
        sha.update(word.to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn validate_source(shader: &[u32]) -> Result<(), String> {
    if shader.len() != SHADER_DWORDS || digest(shader) != SOURCE_SHA {
        return Err("01C4 original program differs from the verified shader".into());
    }
    Ok(())
}

fn authenticate(shader: &[u32]) -> Result<(), String> {
    validate_source(shader)?;
    let source = &shader[..RETAIL_DWORDS];
    let native = rdna2::lower(source)?;
    rdna2::verify(source, &native)?;
    if native.code.len() != NATIVE_DWORDS
        || native.vgprs != NATIVE_VGPRS
        || native.branches != 10
        || native.mads != 0
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
        || !native.islands.is_empty()
        || digest(&native.code) != NATIVE_SHA
    {
        return Err("01C4 native program differs from the verified shader".into());
    }
    Ok(())
}

fn validate_launch(request: &Request) -> Result<(u64, usize, Option<usize>), String> {
    let [lo, hi, count, p, q, phases, shift] = request.user_data[..7].try_into().unwrap();
    if !(2..=MAX_RECORDS).contains(&count)
        || request.threads != [64, 1, 1]
        || request.rsrc != [0x402c_0084, 0x0002_008e, 0]
        || request.initiator != 0x41
        || hi > u16::MAX.into()
        || lo & 3 != 0
    {
        return Err("01C4 launch differs from the checked Wave64 LDS profile".into());
    }
    let rounded = count.next_power_of_two();
    let padded = rounded.max(GROUP_ROWS);
    let address = u64::from(lo) | (u64::from(hi) << 32);
    let bytes = count as usize * RECORD_BYTES;
    if request.groups != [padded / GROUP_ROWS, 1, 1]
        || address < (2 * PAGE_BYTES) as u64
        || address + bytes as u64 > VA_LIMIT
    {
        return Err("01C4 record table or padded launch size is out of range".into());
    }

    let levels = rounded.min(GROUP_ROWS).ilog2();
    // Each wave covers two disjoint sets of 64 records. The first fused pass sorts
    // independently inside each 128-row run. Later pairs of dispatches merge two
    // runs, first with a strided LDS pass and then with the remaining local stages.
    let ordered_run = if [p, q, phases, shift] == [1, 1, levels * (levels + 1) / 2, 0] {
        Some(GROUP_ROWS as usize)
    } else if p.is_power_of_two() && p >= GROUP_ROWS && p <= (padded / 2).min(MAX_MERGE_RUN) {
        let merge_levels = p.ilog2() - 6;
        if [q, phases, shift] == [p, 7, merge_levels] {
            None
        } else if [q, phases, shift] == [p / GROUP_ROWS, merge_levels, 0] {
            Some((2 * p) as usize)
        } else {
            return Err("01C4 merge controls differ from the bounded compare network".into());
        }
    } else {
        return Err("01C4 sort controls differ from the bounded compare network".into());
    };
    Ok((address, bytes, ordered_run))
}

fn records(bytes: &[u8]) -> impl Iterator<Item = Record> + '_ {
    bytes.chunks_exact(RECORD_BYTES).map(|record| {
        std::array::from_fn(|index| {
            let start = 4 * index;
            u32::from_le_bytes(record[start..start + 4].try_into().unwrap())
        })
    })
}

fn key([low, high, triangle, object]: Record) -> [u32; 4] {
    [high, low, object & RECORD_MASK, triangle]
}

fn validate_input(before: &[u8], count: u32) -> Result<(), String> {
    let triangle_limit = count.min(MAX_TRIANGLES);
    for (index, [low, high, triangle, object]) in records(before).enumerate() {
        // D53E emits two 30-bit Morton words, a local triangle ordinal and a
        // masked object. The finite-geometry profile excludes NaN sentinel rows.
        if (low | high | object) > RECORD_MASK || triangle >= triangle_limit {
            return Err(format!(
                "01C4 record {index} differs from the D53E output format"
            ));
        }
    }
    Ok(())
}

/// Authenticates the original program and launch and describes its complete in-place
/// table without reading guest data. Retirement and typed source proof remain with the caller.
pub fn validate(request: &Request, shader: &[u32]) -> Result<std::ops::Range<u64>, String> {
    let (address, bytes, _) = validate_launch(request)?;
    validate_source(shader)?;
    Ok(address..address + bytes as u64)
}

/// Captures exactly the verified Morton table before a sort pass. The ordered reader
/// must supply complete D53E output or the preceding retired sort pass of the same
/// table. The record format alone does not establish this queue dependency.
pub fn prepare(
    request: &Request,
    shader: &[u32],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let (address, bytes, ordered_run) = validate_launch(request)?;
    authenticate(shader)?;
    let mut before = vec![0; bytes];
    read(address, &mut before)
        .map_err(|err| format!("01C4 ordered D53E record table {address:#x}+{bytes:#x}: {err}"))?;
    validate_input(&before, request.user_data[2])?;
    Ok(Plan {
        request: *request,
        address,
        before,
        ordered_run,
    })
}

fn check_output(plan: &Plan, output: &[u8]) -> Result<(), String> {
    if output.len() != plan.before.len() {
        return Err("01C4 returned the wrong record extent".into());
    }
    let mut multiplicity = HashMap::<Record, usize>::new();
    for record in records(&plan.before) {
        *multiplicity.entry(record).or_default() += 1;
    }
    for record in records(output) {
        let remaining = multiplicity
            .get_mut(&record)
            .filter(|remaining| **remaining != 0)
            .ok_or("01C4 changed a Morton record or its multiplicity")?;
        *remaining -= 1;
    }
    if let Some(rows) = plan.ordered_run {
        for run in output.chunks(rows * RECORD_BYTES) {
            if !records(run).map(key).is_sorted() {
                return Err("01C4 completed run is outside Morton order".into());
            }
        }
    }
    Ok(())
}

fn compare_arguments(request: &Request, input: u64, output: u64, p: u32, q: u32) -> [u32; 16] {
    let [_, _, count, initial_p, initial_q, _, shift] = request.user_data[..7].try_into().unwrap();
    let [tx, ty, tz] = request.threads;
    let [gx, gy, gz] = request.groups;
    [
        input as u32,
        (input >> 32) as u32,
        output as u32,
        (output >> 32) as u32,
        count,
        shift,
        initial_q >> shift,
        u32::from(initial_p == initial_q),
        q >> shift,
        u32::from(p == q),
        tx,
        ty,
        tz,
        gx,
        gy,
        gz,
    ]
}

fn compare_dispatch(request: &Request, code: u64, args: u64) -> pm4::Stream {
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code,
        rsrc1: COMPARE_RSRC1,
        rsrc2: COMPARE_RSRC2,
        rsrc3: 0,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![args as u32, (args >> 32) as u32],
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    stream
}

fn guarded_table<'b>(buffer: &'b mut Buffer<'_>, end: usize) -> Result<&'b mut [u8], String> {
    let bytes = buffer.try_bytes()?;
    if bytes[..PAGE_BYTES]
        .iter()
        .chain(&bytes[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("01C4 changed bytes outside the ordered table".into());
    }
    Ok(&mut bytes[PAGE_BYTES..end])
}

/// Runs the authenticated original compare schedule on guarded private GTT tables.
/// Each completed GPU step supplies the next step's records.
pub fn execute(device: &Device, context: &Context<'_>, plan: &Plan) -> Result<Vec<u8>, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err("preexisting 01C4 context reset".into());
    }

    // Preserve the original table's checked guest aperture before using private addresses.
    let guest_end = plan.address + plan.before.len() as u64;
    if guest_end.next_multiple_of(PAGE_BYTES as u64) + PAGE_BYTES as u64 > VA_LIMIT {
        return Err("01C4 guarded table exceeds the native aperture".into());
    }
    let end = PAGE_BYTES + plan.before.len();
    let total = (end + PAGE_BYTES).next_multiple_of(PAGE_BYTES);
    let mut input = device.alloc(total as u64, DOMAIN_GTT)?;
    let mut output = device.alloc(total as u64, DOMAIN_GTT)?;
    for storage in [&mut input, &mut output] {
        if storage.va == 0
            || !storage.va.is_multiple_of(PAGE_BYTES as u64)
            || storage
                .va
                .checked_add(storage.size)
                .is_none_or(|end| end > VA_LIMIT)
            || storage.size < total as u64
        {
            return Err("01C4 private table is outside the native aperture".into());
        }
        storage.try_bytes()?.fill(GUARD);
    }
    if input.va < output.va + output.size && output.va < input.va + input.size {
        return Err("01C4 private input and output allocations overlap".into());
    }
    input.try_bytes()?[PAGE_BYTES..end].copy_from_slice(&plan.before);

    if digest(&COMPARE_CODE) != COMPARE_SHA {
        return Err("01C4 GPU compare program differs from the verified program".into());
    }
    let code = device.alloc_shader(&COMPARE_CODE)?;
    if code.va == 0 || code.va >= VA_LIMIT || !code.va.is_multiple_of(256) {
        return Err("01C4 program address is outside the native aperture".into());
    }
    let [mut p, mut q, phases] = plan.request.user_data[3..6].try_into().unwrap();
    for phase in 0..phases {
        let arguments = compare_arguments(
            &plan.request,
            input.va + PAGE_BYTES as u64,
            output.va + PAGE_BYTES as u64,
            p,
            q,
        );
        let mut args = device.alloc(size_of_val(&arguments) as u64, DOMAIN_GTT)?;
        args.try_dwords()?[..arguments.len()].copy_from_slice(&arguments);
        let stream = compare_dispatch(&plan.request, code.va, args.va);
        let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
        ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
        let completed = context.submit_on_and_wait(
            &ring,
            &ib,
            stream.dw.len(),
            &[&ib, &code, &args, &input, &output],
            TIMEOUT,
        )?;
        let reset = context.query_reset_flags()?;
        if !matches!(completed, Wait::Done(_)) || reset != 0 {
            return Err(format!(
                "01C4 compare step {phase} did not complete cleanly ({completed:?}, reset {reset:#x})"
            ));
        }
        guarded_table(&mut input, end)?;
        guarded_table(&mut output, end)?;
        std::mem::swap(&mut input, &mut output);
        (p, q) = if q <= 1 { (2 * p, 2 * p) } else { (p, q / 2) };
    }
    let result = guarded_table(&mut input, end)?;
    check_output(plan, result)?;
    Ok(result.to_vec())
}

// Verified GFX1036 compare kernel. Workgroup and lane select two rows of the original
// network step. The initial stride and mirror mode map those rows back to global
// indices, including the complemented low group bits of the mirrored right half.
// The kernel compares [Morton high, Morton low, object & 0x3fffffff, triangle].
// Each lane writes both selected records to its exclusive output rows. If the right
// row is padding, it copies only the left record; a padded left row exits.
#[rustfmt::skip]
const COMPARE_CODE: [u32; 182] = [
    0xbe850380,                          // s_mov_b32 s5, 0
    0xf4040180, 0xfa000000,              // s_load_dwordx2 s[6:7], s[0:1], null
    0xf4040200, 0xfa000008,              // s_load_dwordx2 s[8:9], s[0:1], 0x8
    0xf4000280, 0xfa000010,              // s_load_dword s10, s[0:1], 0x10
    0xf40002c0, 0xfa000014,              // s_load_dword s11, s[0:1], 0x14
    0xf4000300, 0xfa000018,              // s_load_dword s12, s[0:1], 0x18
    0xf4000340, 0xfa00001c,              // s_load_dword s13, s[0:1], 0x1c
    0xf4000380, 0xfa000020,              // s_load_dword s14, s[0:1], 0x20
    0xf40003c0, 0xfa000024,              // s_load_dword s15, s[0:1], 0x24

    0xbe900302,                          // s_mov_b32 s16, s2
    0x7e060300,                          // v_mov_b32_e32 v3, v0
    0xbf8cc07f,                          // s_waitcnt lgkmcnt(0)
    0x8091810e,                          // s_sub_u32 s17, s14, 1
    0x36080611,                          // v_and_b32_e32 v4, s17, v3
    0x4c0a0903,                          // v_sub_nc_u32_e32 v5, v3, v4
    0x34060a81,                          // v_lshlrev_b32_e32 v3, 1, v5
    0x4a0a0903,                          // v_add_nc_u32_e32 v5, v3, v4
    0xd4c50011, 0x0001000f,              // v_cmp_ne_u32_e64 s17, s15, 0
    0x930f0e82,                          // s_mul_i32 s15, 2, s14
    0x8092810f,                          // s_sub_u32 s18, s15, 1
    0x3a0c0812,                          // v_xor_b32_e32 v6, s18, v4
    0x4a0e080e,                          // v_add_nc_u32_e32 v7, s14, v4
    0xd5010004, 0x00460d07,              // v_cndmask_b32_e64 v4, v7, v6, s17
    0x4a0c0903,                          // v_add_nc_u32_e32 v6, v3, v4
    0x8f0e0b81,                          // s_lshl_b32 s14, 1, s11
    0x808f810e,                          // s_sub_u32 s15, s14, 1
    0x870e0f10,                          // s_and_b32 s14, s16, s15
    0x90110b10,                          // s_lshr_b32 s17, s16, s11
    0x9310ff11, 0x00000080,              // s_mul_i32 s16, s17, 0x80
    0xd4c50011, 0x0001000d,              // v_cmp_ne_u32_e64 s17, s13, 0
    0x36060a0c,                          // v_and_b32_e32 v3, s12, v5
    0xd4c5000d, 0x00010103,              // v_cmp_ne_u32_e64 s13, v3, 0
    0x87120d11,                          // s_and_b32 s18, s17, s13
    0xd5010003, 0x00481e80,              // v_cndmask_b32_e64 v3, 0, s15, s18
    0x36080c0c,                          // v_and_b32_e32 v4, s12, v6
    0xd4c5000c, 0x00010104,              // v_cmp_ne_u32_e64 s12, v4, 0
    0x870d0c11,                          // s_and_b32 s13, s17, s12
    0xd5010004, 0x00341e80,              // v_cndmask_b32_e64 v4, 0, s15, s13
    0x4a0e0a10,                          // v_add_nc_u32_e32 v7, s16, v5
    0x340a0e0b,                          // v_lshlrev_b32_e32 v5, s11, v7
    0x3a0e060e,                          // v_xor_b32_e32 v7, s14, v3
    0x4a060f05,                          // v_add_nc_u32_e32 v3, v5, v7
    0x4a0a0c10,                          // v_add_nc_u32_e32 v5, s16, v6
    0x340c0a0b,                          // v_lshlrev_b32_e32 v6, s11, v5
    0x3a0a080e,                          // v_xor_b32_e32 v5, s14, v4
    0x4a080b06,                          // v_add_nc_u32_e32 v4, v6, v5

    0xd4c6000b, 0x00001503,              // v_cmp_ge_u32_e64 s11, v3, s10
    0xbe8c3c0b,                          // s_and_saveexec_b32 s12, s11
    0xbf880003,                          // s_cbranch_execz 3
    0x88057e05,                          // s_or_b32 s5, s5, exec_lo
    0xbefe0380,                          // s_mov_b32 exec_lo, 0
    0xbf820000,                          // s_branch 0
    0x8a7e050c,                          // s_andn2_b32 exec_lo, s12, s5
    0xbf88006e,                          // s_cbranch_execz 110

    0x340a0682,                          // v_lshlrev_b32_e32 v5, 2, v3
    0x34060882,                          // v_lshlrev_b32_e32 v3, 2, v4
    0x340c0a82,                          // v_lshlrev_b32_e32 v6, 2, v5
    0xdc308000, 0x07060006,              // global_load_dword v7, v6, s[6:7]
    0x4a100a81,                          // v_add_nc_u32_e32 v8, 1, v5
    0x34121082,                          // v_lshlrev_b32_e32 v9, 2, v8
    0xdc308000, 0x08060009,              // global_load_dword v8, v9, s[6:7]
    0x4a140a82,                          // v_add_nc_u32_e32 v10, 2, v5
    0x34161482,                          // v_lshlrev_b32_e32 v11, 2, v10
    0xdc308000, 0x0a06000b,              // global_load_dword v10, v11, s[6:7]
    0x4a180a83,                          // v_add_nc_u32_e32 v12, 3, v5
    0x340a1882,                          // v_lshlrev_b32_e32 v5, 2, v12
    0xdc308000, 0x0c060005,              // global_load_dword v12, v5, s[6:7]
    0xd4c6000b, 0x00001504,              // v_cmp_ge_u32_e64 s11, v4, s10
    0xbe8a3c0b,                          // s_and_saveexec_b32 s10, s11
    0xbf8c3f70,                          // s_waitcnt vmcnt(0)
    0xbf88000b,                          // s_cbranch_execz 11
    0xdc708000, 0x00080706,              // global_store_dword v6, v7, s[8:9]
    0xdc708000, 0x00080809,              // global_store_dword v9, v8, s[8:9]
    0xdc708000, 0x00080a0b,              // global_store_dword v11, v10, s[8:9]
    0xdc708000, 0x00080c05,              // global_store_dword v5, v12, s[8:9]
    0x88057e05,                          // s_or_b32 s5, s5, exec_lo
    0xbefe0380,                          // s_mov_b32 exec_lo, 0
    0xbf820000,                          // s_branch 0
    0x8a7e050a,                          // s_andn2_b32 exec_lo, s10, s5
    0xbf88004b,                          // s_cbranch_execz 75

    0x34080682,                          // v_lshlrev_b32_e32 v4, 2, v3
    0xdc308000, 0x0d060004,              // global_load_dword v13, v4, s[6:7]
    0x4a1c0681,                          // v_add_nc_u32_e32 v14, 1, v3
    0x341e1c82,                          // v_lshlrev_b32_e32 v15, 2, v14
    0xdc308000, 0x0e06000f,              // global_load_dword v14, v15, s[6:7]
    0x4a200682,                          // v_add_nc_u32_e32 v16, 2, v3
    0x34222082,                          // v_lshlrev_b32_e32 v17, 2, v16
    0xdc308000, 0x10060011,              // global_load_dword v16, v17, s[6:7]
    0x4a240683,                          // v_add_nc_u32_e32 v18, 3, v3
    0x34062482,                          // v_lshlrev_b32_e32 v3, 2, v18
    0xdc308000, 0x12060003,              // global_load_dword v18, v3, s[6:7]
    0x362618ff, 0x3fffffff,              // v_and_b32_e32 v19, 0x3fffffff, v12
    0xbf8c3f70,                          // s_waitcnt vmcnt(0)

    0x362824ff, 0x3fffffff,              // v_and_b32_e32 v20, 0x3fffffff, v18
    0xd4c40005, 0x00021d08,              // v_cmp_gt_u32_e64 s5, v8, v14
    0xd4c20006, 0x00021d08,              // v_cmp_eq_u32_e64 s6, v8, v14
    0xd4c40007, 0x00021b07,              // v_cmp_gt_u32_e64 s7, v7, v13
    0xd4c2000a, 0x00021b07,              // v_cmp_eq_u32_e64 s10, v7, v13
    0xd4c4000b, 0x00022913,              // v_cmp_gt_u32_e64 s11, v19, v20
    0xd4c2000c, 0x00022913,              // v_cmp_eq_u32_e64 s12, v19, v20
    0xd4c4000d, 0x0002210a,              // v_cmp_gt_u32_e64 s13, v10, v16
    0x870e0d0c,                          // s_and_b32 s14, s12, s13
    0x880c0e0b,                          // s_or_b32 s12, s11, s14
    0x870b0c0a,                          // s_and_b32 s11, s10, s12
    0x880a0b07,                          // s_or_b32 s10, s7, s11
    0x87070a06,                          // s_and_b32 s7, s6, s10
    0x88060705,                          // s_or_b32 s6, s5, s7
    0x8a077e05,                          // s_andn2_b32 s7, s5, exec_lo
    0x870a7e06,                          // s_and_b32 s10, s6, exec_lo
    0x88050a07,                          // s_or_b32 s5, s7, s10

    0xd5010013, 0x00161b07,              // v_cndmask_b32_e64 v19, v7, v13, s5
    0xdc708000, 0x00081306,              // global_store_dword v6, v19, s[8:9]
    0xd5010006, 0x00161d08,              // v_cndmask_b32_e64 v6, v8, v14, s5
    0xdc708000, 0x00080609,              // global_store_dword v9, v6, s[8:9]
    0xd5010006, 0x0016210a,              // v_cndmask_b32_e64 v6, v10, v16, s5
    0xdc708000, 0x0008060b,              // global_store_dword v11, v6, s[8:9]
    0xd5010006, 0x0016250c,              // v_cndmask_b32_e64 v6, v12, v18, s5
    0xdc708000, 0x00080605,              // global_store_dword v5, v6, s[8:9]
    0xd5010005, 0x00160f0d,              // v_cndmask_b32_e64 v5, v13, v7, s5
    0xdc708000, 0x00080504,              // global_store_dword v4, v5, s[8:9]
    0xd5010004, 0x0016110e,              // v_cndmask_b32_e64 v4, v14, v8, s5
    0xdc708000, 0x0008040f,              // global_store_dword v15, v4, s[8:9]
    0xd5010004, 0x00161510,              // v_cndmask_b32_e64 v4, v16, v10, s5
    0xdc708000, 0x00080411,              // global_store_dword v17, v4, s[8:9]
    0xd5010004, 0x00161912,              // v_cndmask_b32_e64 v4, v18, v12, s5
    0xdc708000, 0x00080403,              // global_store_dword v3, v4, s[8:9]
    0xbf810000,                          // s_endpgm
];
