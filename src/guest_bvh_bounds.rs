//! Ordered fixed-address replay of the guest B87F triangle bounds dispatch.

pub mod leaf;
pub mod morton;

use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_cull::windows::{Access, CompletedRun, Limits, Plan as Windows, Snapshot, Span},
    isa::rdna2,
    pm4,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

pub const SHADER_DWORDS: usize = 152;
pub const OUTPUT_BYTES: usize = 24;
pub const MAX_TRIANGLES: u32 = 0x69c2;

const CALLER_RETAIL_DWORDS: usize = 137;
const INDEX_CALLABLE_DWORDS: usize = 85;
const POSITION_CALLABLE_DWORDS: usize = 54;
const VA_LIMIT: u64 = 1 << 48;
const INDEX_OFFSET_LIMIT: u64 = 1 << 31;
const TIMEOUT: Duration = Duration::from_secs(2);
const RETURN_PC: u32 = 0xbefd_210e;
const END_PROGRAM: u32 = 0xbf81_0000;
const INITIAL_BOUNDS: [u32; 6] = [
    0x7f80_0000,
    0x7f80_0000,
    0x7f80_0000,
    0xff80_0000,
    0xff80_0000,
    0xff80_0000,
];

const CALLER_SHA: &str = "00b3fcca4f8dc5eee5f8cd46a5858ef539c302fc432ce643122bf50cea820c67";
const INDEX_SHA: [&str; 2] = [
    "34b044b28d4312f2eb9f25bd20feba64edcda4e2a47b17c8d3b06af9e4213b24",
    "c2a0f1e362cec613adbea42db8898f1bfe7a664b2fa521322d3b3620a1246a26",
];
const POSITION_SHA: &str = "07ff814c100ce710430b07ecff5a76b2fe7ec2cf5f2a01349b98e38145b71623";
const NATIVE_CALLER_SHA: &str = "752e0c8998d808272e45a540173e399e9d2eddfadc0969576ff6a41a4c959bc5";
const NATIVE_POSITION_SHA: &str =
    "66c1364188644955d22e1d69de994cdf4a0df0e37263d1f6b52a3eb81a196122";

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub rsrc: [u32; 3],
    pub initiator: u32,
    pub user_data: [u32; 15],
}

pub struct Plan {
    native: NativePlan,
    before: [u8; OUTPUT_BYTES],
}

impl Plan {
    pub fn output_guest_va(&self) -> u64 {
        self.native.output.address
    }
}

struct NativePlan {
    request: Request,
    output: Span,
    windows: Windows,
    caller: rdna2::Lowered,
    callables: Callables,
}

struct Callables {
    index_va: u64,
    index: rdna2::Lowered,
    position_va: u64,
    position: rdna2::Lowered,
}

type Captures = Vec<(u64, Vec<u8>)>;

fn digest(words: &[u32]) -> String {
    let mut sha = Sha256::new();
    for word in words {
        sha.update(word.to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn lower(
    source: &[u32],
    callable: bool,
    expected_shape: [usize; 4],
    expected_sha: &str,
) -> Result<rdna2::Lowered, String> {
    let mut verified_source = source.to_vec();
    if callable {
        if verified_source.last() != Some(&RETURN_PC) {
            return Err("B87F callable is missing its no-link return".into());
        }
        // The shared verifier expects an end instruction. The executable returns before it.
        verified_source.push(END_PROGRAM);
    }
    let mut native = rdna2::lower(&verified_source)?;
    rdna2::verify(&verified_source, &native)?;
    if callable {
        let mut returns = native
            .code
            .iter()
            .enumerate()
            .filter_map(|(index, &word)| (word == RETURN_PC).then_some(index));
        let index = returns
            .next()
            .ok_or("B87F native callable is missing its no-link return")?;
        if returns.next().is_some() || native.code.get(index + 1) != Some(&END_PROGRAM) {
            return Err("B87F native callable return must precede its verified end marker".into());
        }
        native.code.truncate(index + 1);
    }
    let shape = [
        native.code.len(),
        native.vgprs as usize,
        native.mads,
        native.branches,
    ];
    if shape != expected_shape
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
        || !native.islands.is_empty()
        || (callable && native.code.last() != Some(&RETURN_PC))
        || digest(&native.code) != expected_sha
    {
        return Err("B87F native shader differs from the verified program".into());
    }
    Ok(native)
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn pointer(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn check_span(address: u64, bytes: usize, alignment: u64) -> Result<(), String> {
    if address < 4096
        || !address.is_multiple_of(alignment)
        || address
            .checked_add(bytes as u64)
            .is_none_or(|end| end > VA_LIMIT || (address < 1 << 32 && end > 1 << 32))
    {
        return Err(format!(
            "B87F guest span {address:#x}+{bytes:#x} is outside the checked aperture"
        ));
    }
    Ok(())
}

fn read_bytes(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    role: &str,
    address: u64,
    bytes: usize,
) -> Result<Vec<u8>, String> {
    check_span(address, bytes, 4)?;
    let mut data = vec![0; bytes];
    read(address, &mut data)
        .map_err(|err| format!("B87F {role} {address:#x}+{bytes:#x}: {err}"))?;
    Ok(data)
}

fn snapshot<'a>(
    snapshots: &'a mut Vec<(u64, Vec<u8>)>,
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    role: &str,
    address: u64,
    bytes: usize,
) -> Result<&'a [u8], String> {
    snapshots.push((address, read_bytes(read, role, address, bytes)?));
    Ok(&snapshots.last().unwrap().1)
}

fn shader_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn validate_coordinates(header: &[u8], translation: [f32; 3]) -> Result<(), String> {
    if word(header, 12) > 2 || translation.iter().any(|value| !value.is_finite()) {
        return Err(
            "B87F packed position axis mode or translation differs from the checked profile".into(),
        );
    }
    let translated_max = translation
        .into_iter()
        .map(|value| f64::from(value).abs())
        .fold(0.0, f64::max);
    for (axis, raw_max) in [0xff_ffff, 0xff_ffff, 0xffff].into_iter().enumerate() {
        let min = f64::from(f32::from_bits(word(header, axis * 4))).abs();
        let scale = f64::from(f32::from_bits(word(header, 16 + axis * 4))).abs();
        // Lowering splits the nonfused guest operation into separate arithmetic instructions.
        let bound = min + scale * f64::from(raw_max) + translated_max;
        if !bound.is_finite() || bound > f64::from(f32::MAX) / 2.0 {
            return Err("B87F position decode can produce nonfinite coordinates".into());
        }
    }
    Ok(())
}

fn snapshot_mesh(
    snapshots: &mut Vec<(u64, Vec<u8>)>,
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mesh: u64,
    packed: u64,
    triangle_count: u32,
    translation: [f32; 3],
) -> Result<(), String> {
    check_span(mesh, 8, 4)?;
    check_span(packed, 1, 4)?;
    let header = snapshot(snapshots, read, "mesh header", mesh, 8)?;
    let cluster_count = word(header, 0) & 0x1_ffff;
    let primitive_count = word(header, 4);
    let primitive_base = 12 + 16 * u64::from(cluster_count);
    let index_base = primitive_base + 4 * u64::from(primitive_count);
    if cluster_count == 0 || triangle_count > primitive_count || index_base >= INDEX_OFFSET_LIMIT {
        return Err("B87F mesh sections exceed the checked index aperture".into());
    }
    let header = snapshot(snapshots, read, "packed header", packed + 0x60, 28)?;
    validate_coordinates(header, translation)?;
    let triangles = shader_words(snapshot(
        snapshots,
        read,
        "triangle words",
        mesh + primitive_base,
        triangle_count as usize * 4,
    )?);

    let mut clusters = BTreeMap::new();
    let mut index_offsets = BTreeSet::new();
    for triangle in triangles {
        let cluster = triangle >> 21;
        if cluster >= cluster_count {
            return Err("B87F triangle selects a cluster outside the declared mesh".into());
        }
        let (first, vertex_count) = match clusters.entry(cluster) {
            std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let span = snapshot(
                    snapshots,
                    read,
                    "cluster header",
                    mesh + 12 + 16 * u64::from(cluster),
                    8,
                )?;
                let counts = word(span, 0);
                let first = (word(span, 4) & 0xffff) | ((counts << 2) & 0x1_0000);
                *entry.insert((first, (counts & 127) + 1))
            }
        };
        for shift in [0, 7, 14] {
            let local = (triangle >> shift) & 127;
            let address = index_base + 2 * u64::from(first + local);
            if local >= vertex_count || address >= INDEX_OFFSET_LIMIT {
                return Err(
                    "B87F triangle vertex is outside the checked cluster or index aperture".into(),
                );
            }
            index_offsets.insert(address);
        }
    }

    let offsets: Vec<_> = index_offsets.into_iter().collect();
    let mut indices = BTreeSet::new();
    for run in offsets.chunk_by(|left, right| (right & !3) <= (left & !3) + 4) {
        let first = run[0] & !3;
        let end = (run.last().unwrap() & !3) + 4;
        let words = snapshot(
            snapshots,
            read,
            "vertex indices",
            mesh + first,
            (end - first) as usize,
        )?;
        for &offset in run {
            let relative = (offset - first) as usize;
            let index = u16::from_le_bytes(words[relative..relative + 2].try_into().unwrap());
            indices.insert(u64::from(index));
        }
    }
    let indices: Vec<_> = indices.into_iter().collect();
    for run in indices.chunk_by(|left, right| *right == *left + 1) {
        snapshot(
            snapshots,
            read,
            "packed vertices",
            packed + 0x80 + 8 * run[0],
            8 * run.len(),
        )?;
    }
    Ok(())
}

impl Callables {
    fn capture(
        read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
        index_code: u64,
        position_code: u64,
    ) -> Result<Self, String> {
        let original_index = shader_words(&read_bytes(
            read,
            "index callable",
            index_code,
            INDEX_CALLABLE_DWORDS * 4,
        )?);
        let index_sha = digest(&original_index);
        if !INDEX_SHA.contains(&index_sha.as_str()) {
            return Err("B87F original index callable differs from both verified variants".into());
        }
        let index = lower(&original_index, true, [85, 16, 0, 0], &index_sha)?;
        let original_position = shader_words(&read_bytes(
            read,
            "position callable",
            position_code,
            POSITION_CALLABLE_DWORDS * 4,
        )?);
        if digest(&original_position) != POSITION_SHA {
            return Err("B87F original position callable differs from the verified program".into());
        }
        let position = lower(
            &original_position,
            true,
            [63, 17, 3, 0],
            NATIVE_POSITION_SHA,
        )?;

        Ok(Self {
            index_va: index_code,
            index,
            position_va: position_code,
            position,
        })
    }

    fn windows(
        &self,
        snapshots: &Captures,
        output: Span,
        before: &[u8],
        additional_protected: &[Span],
        extra_capture: usize,
    ) -> Result<Windows, String> {
        let mut views: Vec<_> = snapshots
            .iter()
            .map(|(address, bytes)| Snapshot {
                address: *address,
                bytes,
                access: Access::ReadOnly,
            })
            .collect();
        let mut protected: Vec<_> = views
            .iter()
            .map(|view| Span {
                address: view.address,
                bytes: view.bytes.len() as u64,
            })
            .collect();
        protected.extend([
            Span {
                address: self.index_va,
                bytes: (INDEX_CALLABLE_DWORDS * 4) as u64,
            },
            Span {
                address: self.position_va,
                bytes: (POSITION_CALLABLE_DWORDS * 4) as u64,
            },
        ]);
        protected.extend_from_slice(additional_protected);
        views.push(Snapshot {
            address: output.address,
            bytes: before,
            access: Access::ReadWrite,
        });
        Windows::new(
            &views,
            &[output],
            &protected,
            Limits {
                spans: 6 * MAX_TRIANGLES as usize + 2048 + 8,
                captured_bytes: 512 * 1024 + extra_capture,
                mapped_bytes: 4 * 1024 * 1024,
            },
        )
    }
}

fn snapshot_geometry(
    snapshots: &mut Captures,
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    geometry: u64,
    position_root: u64,
    triangle_count: u32,
) -> Result<(), String> {
    check_span(geometry, 16, 8)?;
    if geometry < 4104 || geometry + 8 != position_root {
        return Err("B87F index and position roots do not share one geometry row".into());
    }
    let roots = snapshot(snapshots, read, "geometry pointers", geometry, 16)?;
    let mesh = pointer(word(roots, 0), word(roots, 4));
    let packed = pointer(word(roots, 8), word(roots, 12));
    let bytes = snapshot(
        snapshots,
        read,
        "geometry translation",
        position_root + 12,
        12,
    )?;
    let translation = std::array::from_fn(|axis| f32::from_bits(word(bytes, axis * 4)));
    snapshot_mesh(snapshots, read, mesh, packed, triangle_count, translation)
}

/// Captures the complete read closure from one ordered state. The reader must observe the
/// dispatch-time original executable bodies, immutable mesh ranges and the initialized output.
pub fn prepare(
    request: &Request,
    caller: &[u32],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let users = request.user_data;
    let count = users[14];
    if count == 0
        || count > MAX_TRIANGLES
        || request.groups != [count.div_ceil(64), 1, 1]
        || request.threads != [64, 1, 1]
        || request.rsrc != [0x402c_0287, 0x809e, 0]
        || request.initiator != 0x41
        || users[12] >= 25
        || users[13] != 64
        || users[1] >> 16 != 24
        || users[2] != 1
        || users[3] != 0x5204
    {
        return Err("B87F launch or bounds V# differs from the checked profile".into());
    }
    if caller.len() != SHADER_DWORDS || digest(caller) != CALLER_SHA {
        return Err("B87F original caller differs from the verified program".into());
    }
    let caller = lower(
        &caller[..CALLER_RETAIL_DWORDS],
        false,
        [153, 32, 0, 2],
        NATIVE_CALLER_SHA,
    )?;

    let output = Span {
        address: pointer(users[0], users[1] & 0xffff),
        bytes: OUTPUT_BYTES as u64,
    };
    let index_code = pointer(users[4], users[5]);
    let geometry = pointer(users[6], users[7]);
    let position_code = pointer(users[8], users[9]);
    let position_root = pointer(users[10], users[11]);
    check_span(output.address, OUTPUT_BYTES, 8)?;
    let callables = Callables::capture(&mut read, index_code, position_code)?;
    let before: [u8; OUTPUT_BYTES] = read_bytes(
        &mut read,
        "ordered bounds preimage",
        output.address,
        OUTPUT_BYTES,
    )?
    .try_into()
    .unwrap();
    check_preimage(&before)?;

    let mut snapshots = Vec::new();
    snapshot_geometry(&mut snapshots, &mut read, geometry, position_root, count)?;
    let windows = callables.windows(&snapshots, output, &before, &[], 0)?;
    Ok(Plan {
        native: NativePlan {
            request: *request,
            output,
            windows,
            caller,
            callables,
        },
        before,
    })
}

fn set_pointer(user_data: &mut [u32], va: u64) -> Result<(), String> {
    check_span(va, 1, 256)?;
    user_data.copy_from_slice(&[va as u32, (va >> 32) as u32]);
    Ok(())
}

fn bounds(bytes: &[u8; OUTPUT_BYTES]) -> [f32; 6] {
    std::array::from_fn(|index| f32::from_bits(word(bytes, index * 4)))
}

fn ordered_finite(bounds: &[f32; 6]) -> bool {
    bounds.iter().all(|value| value.is_finite())
        && (0..3).all(|axis| bounds[axis] <= bounds[axis + 3])
}

fn check_preimage(bytes: &[u8; OUTPUT_BYTES]) -> Result<(), String> {
    if (0..6).all(|index| word(bytes, index * 4) == INITIAL_BOUNDS[index])
        || ordered_finite(&bounds(bytes))
    {
        return Ok(());
    }
    Err("B87F preimage is neither initialized infinity bounds nor ordered finite bounds".into())
}

fn check_output(before: &[u8; OUTPUT_BYTES], bytes: &[u8]) -> Result<[u8; OUTPUT_BYTES], String> {
    let bytes: [u8; OUTPUT_BYTES] = bytes
        .try_into()
        .map_err(|_| "B87F writeback extent changed")?;
    let after = bounds(&bytes);
    let before = bounds(before);
    if !ordered_finite(&after) {
        return Err("B87F did not produce finite ordered bounds".into());
    }
    if (0..3).any(|axis| after[axis] > before[axis] || after[axis + 3] < before[axis + 3]) {
        return Err("B87F narrowed its prior bounds".into());
    }
    Ok(bytes)
}

impl NativePlan {
    fn execute(
        &self,
        device: &Device,
        context: &Context<'_>,
        callable_registers: [usize; 2],
        user_count: usize,
    ) -> Result<Vec<u8>, String> {
        let ring = gfx::raphael_ring(device, IpType::Compute)?;
        if context.query_reset_flags()? != 0 {
            return Err("preexisting BVH context reset".into());
        }
        let mut pages = Vec::with_capacity(self.windows.pages().len());
        for (index, page) in self.windows.pages().enumerate() {
            let output = self.output.address;
            let writable =
                page.address < output + self.output.bytes && output < page.address + page.bytes;
            let mut bo = if writable {
                device.alloc_at(page.bytes, DOMAIN_GTT, Some(page.address))
            } else {
                device.alloc_gpu_read_only_at(page.bytes, page.address)
            }
            .map_err(|err| format!("BVH map {:#x}+{:#x}: {err}", page.address, page.bytes))?;
            self.windows.stage(index, bo.try_bytes()?)?;
            pages.push(bo);
        }

        let caller = device.alloc_shader(&self.caller.code)?;
        let index = device.alloc_shader(&self.callables.index.code)?;
        let position = device.alloc_shader(&self.callables.position.code)?;
        check_span(caller.va, 1, 256)?;
        let mut users = self.request.user_data;
        let [first, second] = callable_registers;
        set_pointer(&mut users[first..first + 2], index.va)?;
        set_pointer(&mut users[second..second + 2], position.va)?;
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va: caller.va,
            rsrc1: self.request.rsrc[0] & !0x3ff | (pm4::rsrc1(self.caller.vgprs, false) & 0x3f),
            rsrc2: self.request.rsrc[1],
            rsrc3: self.request.rsrc[2],
            threads: self.request.threads,
            groups: self.request.groups,
            user_data: users[..user_count].to_vec(),
            wave32: false,
        }
        .emit(&mut stream);
        stream.pad();
        let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
        ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
        let mut retained = vec![&ib, &caller, &index, &position];
        retained.extend(pages.iter());
        let completed =
            context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &retained, TIMEOUT)?;
        let reset = context.query_reset_flags()?;
        if !matches!(completed, Wait::Done(_)) || reset != 0 {
            return Err(format!(
                "BVH did not complete cleanly ({completed:?}, reset {reset:#x})"
            ));
        }
        let completed = pages
            .iter_mut()
            .map(|bo| {
                Ok(CompletedRun {
                    address: bo.va,
                    bytes: bo.try_bytes()?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let [write] = <[_; 1]>::try_from(self.windows.readback(&completed)?)
            .map_err(|_| "BVH returned an unexpected number of write spans")?;
        if write.address != self.output.address {
            return Err("BVH writeback changed the guest address".into());
        }
        Ok(write.bytes)
    }
}

/// Runs the authenticated traversal on a GFX10.3 compute ring and returns the exact guest
/// writeback only after all immutable and guard bytes have been verified.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
) -> Result<[u8; OUTPUT_BYTES], String> {
    let bytes = plan.native.execute(device, context, [4, 8], 15)?;
    check_output(&plan.before, &bytes)
}
