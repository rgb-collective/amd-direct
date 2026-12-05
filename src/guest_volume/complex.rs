//! Checked gathering and material sampling for the observed volume programs.

use super::{ImageView, Output, Plan, Program, Request};
use crate::{
    amdgpu::{Buffer, DOMAIN_GTT, Device},
    guest_resources::GuestSpan,
    guest_texture::TSharp,
    tile::{self, Layout},
};
use std::ops::Range;

const LOCAL_STRIDE: usize = 0x60;
const LOCAL_BYTES: usize = 0x3c;
const CONSTANTS_STRIDE: usize = 0x2a8;
const CONSTANTS_COUNT: usize = 2;
const CONSTANTS_BYTES: usize = 0x11c;
const RECORD_STRIDE: usize = 0x90;
const RECORD_COUNT: usize = 4;
const ACTIVE_ROWS: usize = 2;
const TABLE_STRIDE: usize = 32;
const TABLE_COUNT: usize = 0x2_0000;
const BUFFER_CONTROL: u32 = 0x5204;
const ADDRESS_LIMIT: u64 = 1 << 48;

struct BufferView {
    descriptor: [u32; 4],
    base: u64,
}

impl BufferView {
    fn checked(bytes: &[u8], stride: usize, count: usize) -> Result<Self, String> {
        let [lo, hi, records, control] = words(bytes);
        if hi >> 16 != stride as u32 || records != count as u32 || control != BUFFER_CONTROL {
            return Err("volume seed buffer descriptor differs from the measured resource".into());
        }
        let base = address(lo, hi & 0xffff);
        checked_range(base, stride * count, 8)?;
        Ok(Self {
            descriptor: [lo, hi, records, control],
            base,
        })
    }

    fn rebase(&self, base: u64, count: usize) -> Result<[u32; 4], String> {
        checked_range(base, 1, 8)?;
        let [_, hi, _, control] = self.descriptor;
        Ok([
            base as u32,
            (hi & !0xffff) | ((base >> 32) as u32),
            count as u32,
            control,
        ])
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|index| word(bytes, index * 4))
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(bytes, offset))
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn checked_range(base: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(bytes as u64)
        .filter(|&end| end <= ADDRESS_LIMIT)
        .ok_or("volume seed guest range exceeds 48-bit addressing")?;
    if base == 0 || !base.is_multiple_of(alignment) || bytes == 0 {
        return Err("volume seed guest range is null, empty or misaligned".into());
    }
    Ok(base..end)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

struct Reader<'a, F> {
    read: F,
    outputs: &'a [ImageView],
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reader<'_, F> {
    fn bytes(
        &mut self,
        label: &str,
        base: u64,
        bytes: &mut [u8],
        alignment: u64,
    ) -> Result<(), String> {
        let range = checked_range(base, bytes.len(), alignment)?;
        if self
            .outputs
            .iter()
            .any(|view| overlaps(&view.guest_range, &range))
        {
            return Err(format!("volume seed {label} overlaps an output"));
        }
        (self.read)(base, bytes)
            .map_err(|error| format!("volume seed {label} {range:#x?}: {error}"))
    }

    fn array<const N: usize>(
        &mut self,
        label: &str,
        base: u64,
        alignment: u64,
    ) -> Result<[u8; N], String> {
        let mut bytes = [0; N];
        self.bytes(label, base, &mut bytes, alignment)?;
        Ok(bytes)
    }
}

struct Image {
    view: TSharp,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
enum Role {
    Gather,
    Sample,
}

impl Role {
    fn descriptor(self, view: TSharp) -> Result<Layout, String> {
        // Compare every non-address control word. The measured 2D standard tiling
        // is shared by Prospero and desktop GFX10.3 for these element sizes.
        let expected = match self {
            Self::Gather => [0xc070_0000, 0x1b4c_17f, 0x9050_0204, 0, 0x0070_0000, 0, 0],
            Self::Sample => [0xca90_0000, 0x00ff_c0ff, 0x905a_0fac, 0, 0x0070_00a0, 0, 0],
        };
        let mut controls: [u32; 7] = view.0[1..].try_into().unwrap();
        controls[0] &= !0xff;
        if controls != expected || !tile::same_on_every_gfx10(view.tile_mode()) {
            return Err(
                "volume seed sampled 2D descriptor differs from the measured layout".into(),
            );
        }
        let format = tile::format(view.format()).ok_or("missing volume seed 2D texture format")?;
        let layout = Layout::new(&view.surface(format, view.max_mip() + 1, 1)?)?;
        let observed_size = match self {
            Self::Gather => 5_406_720,
            Self::Sample => 700_416,
        };
        if layout.total_size != observed_size {
            return Err(
                "volume seed 2D physical footprint differs from the measured layout".into(),
            );
        }
        Ok(layout)
    }

    fn read<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
        self,
        view: TSharp,
        reader: &mut Reader<'_, F>,
    ) -> Result<Image, String> {
        let layout = self.descriptor(view)?;
        let mut bytes = vec![0; layout.total_size as usize];
        let label = match self {
            Self::Gather => "R16 gather backing",
            Self::Sample => "BC1 sampled mip chain",
        };
        reader.bytes(
            label,
            view.base_field(),
            &mut bytes,
            u64::from(layout.base_align),
        )?;
        Ok(Image { view, bytes })
    }
}

pub(super) fn sampled_height_layout(view: TSharp) -> Result<Layout, String> {
    Role::Gather.descriptor(view)
}

struct Sampled {
    slot: u32,
    image: Image,
}

struct Complex {
    local_view: BufferView,
    local: [u8; LOCAL_BYTES],
    sampled: SampledClosure,
}

pub(super) struct SampledClosure {
    constants_view: BufferView,
    records_view: BufferView,
    table_view: BufferView,
    constants: [u8; CONSTANTS_BYTES],
    records: [u8; ACTIVE_ROWS * RECORD_STRIDE],
    gather: Image,
    sampled: Vec<Sampled>,
}

pub(super) struct SampledBindings<'d> {
    global: Buffer<'d>,
    common: Buffer<'d>,
    data: [Buffer<'d>; 4],
    textures: Vec<Buffer<'d>>,
}

impl<'d> SampledBindings<'d> {
    pub(super) fn roots(&self) -> [u64; 2] {
        [self.global.va, self.common.va]
    }

    pub(super) fn buffers(&self) -> Vec<&Buffer<'d>> {
        [&self.global, &self.common]
            .into_iter()
            .chain(self.data.iter())
            .chain(self.textures.iter())
            .collect()
    }

    pub(super) fn common_bytes(&mut self) -> Result<&mut [u8], String> {
        self.common.try_bytes()
    }
}

fn finite(values: impl IntoIterator<Item = f32>) -> Result<(), String> {
    if values.into_iter().any(|value| !value.is_finite()) {
        return Err("volume seed coordinate or coefficient is nonfinite".into());
    }
    Ok(())
}

fn lattice(origin: f32, step: f32) -> [f32; 64] {
    std::array::from_fn(|id| step * (id as f32 + 0.5) + origin)
}

fn interior_gather(values: &[f32; 64], extent: f32) -> bool {
    values.iter().all(|coord| {
        let texel = coord * extent - 0.5;
        texel >= 0.0 && texel < extent - 1.0
    })
}

fn derivative_valid(delta: f32, correction: f32) -> bool {
    // Fractional bilinear weights range from zero to one. Both extremes must
    // have the same sign, and either derivative must stay clear of zero.
    let end = delta + correction;
    delta.is_finite()
        && end.is_finite()
        && delta.signum() == end.signum()
        && delta.abs().min(end.abs()) >= 1.0e-5
}

fn check_coordinates(
    [origin_x, origin_y, origin_z]: [f32; 3],
    step: f32,
    depth: usize,
    constants: &[u8; CONSTANTS_BYTES],
    records: &[u8; ACTIVE_ROWS * RECORD_STRIDE],
) -> Result<(), String> {
    if step <= 0.0 {
        return Err("sampled volume requires a positive voxel scale".into());
    }
    finite([origin_x, origin_y, origin_z, step])?;
    finite(
        (0xa0..0xb8)
            .chain(0xe0..0xf8)
            .chain(0x100..0x11c)
            .step_by(4)
            .map(|offset| float(constants, offset)),
    )?;
    let x = lattice(origin_x, step);
    let y = lattice(origin_y, step);
    let z = lattice(origin_z, step);
    let z = &z[..depth];
    finite(x.into_iter().chain(y).chain(z.iter().copied()))?;
    let gather_x = x.map(|x| (x - float(constants, 0xec)) * float(constants, 0x104));
    let scaled_y = y.map(|y| (float(constants, 0xf0) - y) * float(constants, 0x108));
    let gather_y = scaled_y.map(|y| y + 1.0);
    if !interior_gather(&gather_x, 1536.0) || !interior_gather(&gather_y, 1748.0) {
        return Err("volume seed 2x2 gather reaches outside the checked texture interior".into());
    }
    // v16 and v15 are the horizontal- and vertical-derived factors. Their
    // product is the Z term of the gathered normal, independent of texel data.
    for &u in &gather_x {
        let forward = 2.0 * float(constants, 0x10c) + u;
        let delta = forward - u;
        if !derivative_valid(delta, (-u - delta) + forward) {
            return Err("volume seed gather X normal can be degenerate".into());
        }
    }
    for (&v, &uv) in scaled_y.iter().zip(&gather_y) {
        let next = 2.0 * float(constants, 0x110) + uv - 1.0;
        let delta = v - next;
        if !derivative_valid(delta, (-delta - next) + v) {
            return Err("volume seed gather Y normal can be degenerate".into());
        }
    }
    for row in records.chunks_exact(RECORD_STRIDE) {
        finite(
            [
                0, 4, 8, 0x18, 0x1c, 0x24, 0x28, 0x2c, 0x30, 0x34, 0x38, 0x3c, 0x40, 0x44, 0x48,
                0x50, 0x54, 0x58, 0x60, 0x64, 0x68, 0x70, 0x74, 0x78, 0x80, 0x84,
            ]
            .map(|offset| float(row, offset)),
        )?;
        if word(row, 0x88) > 2 {
            return Err(
                "volume seed sampled-vector mode is outside the three audited branches".into(),
            );
        }
        let u = x.map(|x| (x - float(row, 0)) * float(row, 0x18));
        let v = y.map(|y| (float(row, 4) - y) * float(row, 0x1c) + 1.0);
        let lod = z.iter().map(|&z| (z - float(row, 8)) * float(row, 0x84));
        if u.into_iter().chain(v).any(|uv| !(0.0..=1.0).contains(&uv)) {
            return Err("volume seed explicit sample exceeds its normalized extent".into());
        }
        finite(lod)?;
    }
    Ok(())
}

fn capture(
    request: &Request,
    srt: GuestSpan<'_>,
    plan: &Plan,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Complex, String> {
    if !matches!(plan.program, Program::Seed { flags } if flags & 1 != 0) {
        return Err("sampled volume seed requires its material sampling flag".into());
    }
    let mut reader = Reader {
        read,
        outputs: &plan.views.outputs,
    };
    let local_view = BufferView::checked(srt.bytes, LOCAL_STRIDE, 1)?;
    let local = reader.array("local scalars", local_view.base, 4)?;
    if word(&local, 0x38) != 0 {
        return Err("volume seed requires measured zero alpha".into());
    }
    let origin = [0, 4, 8].map(|offset| float(&local, offset));
    let depth = (request.groups[2] * request.threads[2]) as usize;
    let sampled = read_sampled(request, origin, float(&local, 0x30), depth, &mut reader)?;
    Ok(Complex {
        local_view,
        local,
        sampled,
    })
}

/// The active sampled branches in propagation share the seed's 2D inputs and
/// lattice extents, with the origins and scale at different offsets.
/// The caller authenticates the shader and checks that the branch is active.
pub(super) fn capture_sampled(
    request: &Request,
    outputs: &[ImageView],
    origin: [f32; 3],
    step: f32,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<SampledClosure, String> {
    if !matches!(request.groups, [16, 16, 8 | 16]) || request.threads != [4; 3] {
        return Err("sampled propagation requires a verified 32- or 64-depth lattice".into());
    }
    let depth = (request.groups[2] * request.threads[2]) as usize;
    capture_sampled_at_depth(request, outputs, origin, step, depth, read)
}

pub(super) fn capture_sampled_at_depth(
    request: &Request,
    outputs: &[ImageView],
    origin: [f32; 3],
    step: f32,
    depth: usize,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<SampledClosure, String> {
    let mut reader = Reader { read, outputs };
    read_sampled(request, origin, step, depth, &mut reader)
}

fn read_sampled<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    request: &Request,
    origin: [f32; 3],
    step: f32,
    depth: usize,
    reader: &mut Reader<'_, F>,
) -> Result<SampledClosure, String> {
    let user = request.user_data;
    let global = address(user[0], user[1]);
    let common = address(user[2], user[3]);
    checked_range(global, 0x20, 8)?;
    checked_range(common, 0x170, 8)?;
    let constants_vsharp: [u8; 16] = reader.array("shared scalar V#", common, 4)?;
    let constants_view = BufferView::checked(&constants_vsharp, CONSTANTS_STRIDE, CONSTANTS_COUNT)?;
    let constants = reader.array("shared scalar values", constants_view.base, 4)?;
    if word(&constants, 0) != ACTIVE_ROWS as u32 {
        return Err("volume seed loop count differs from the two audited material records".into());
    }
    let records_vsharp: [u8; 16] = reader.array("material records V#", common + 0x60, 4)?;
    let records_view = BufferView::checked(&records_vsharp, RECORD_STRIDE, RECORD_COUNT)?;
    let records = reader.array("two material records", records_view.base, 4)?;

    check_coordinates(origin, step, depth, &constants, &records)?;
    let table_vsharp: [u8; 16] = reader.array("sampled T# table V#", global + 0x10, 4)?;
    let table_view = BufferView::checked(&table_vsharp, TABLE_STRIDE, TABLE_COUNT)?;
    let gather_tsharp: [u8; TABLE_STRIDE] = reader.array("gather T#", common + 0x150, 8)?;

    let mut slots = [word(&records, 0x8c), word(&records, RECORD_STRIDE + 0x8c)];
    if slots
        .iter()
        .any(|&slot| slot == 0 || slot as usize >= TABLE_COUNT)
    {
        return Err("volume seed material texture slot is outside the descriptor table".into());
    }
    slots.sort_unstable();
    let mut sampled = Vec::<Sampled>::with_capacity(ACTIVE_ROWS);
    let gather = Role::Gather.read(TSharp(words(&gather_tsharp)), reader)?;
    for slot in slots {
        if sampled.last().is_some_and(|previous| previous.slot == slot) {
            continue;
        }
        let descriptor: [u8; TABLE_STRIDE] = reader.array(
            "material texture T#",
            table_view.base + u64::from(slot) * TABLE_STRIDE as u64,
            8,
        )?;
        sampled.push(Sampled {
            slot,
            image: Role::Sample.read(TSharp(words(&descriptor)), reader)?,
        });
    }
    Ok(SampledClosure {
        constants_view,
        records_view,
        table_view,
        constants,
        records,
        gather,
        sampled,
    })
}

fn upload<'d>(
    device: &'d Device,
    bytes: &[u8],
    capacity: usize,
    alignment: u64,
) -> Result<Buffer<'d>, String> {
    if bytes.len() > capacity {
        return Err("volume seed input exceeds its private BO size".into());
    }
    let mut buffer = device.alloc(capacity as u64, DOMAIN_GTT)?;
    checked_range(buffer.va, capacity, alignment)?;
    let storage = buffer.try_bytes()?;
    storage.fill(0);
    storage[..bytes.len()].copy_from_slice(bytes);
    Ok(buffer)
}

fn write_words(storage: &mut [u8], words: &[u32]) {
    for (dest, word) in storage.chunks_exact_mut(4).zip(words) {
        dest.copy_from_slice(&word.to_le_bytes());
    }
}

fn mount_image<'d>(device: &'d Device, image: &Image) -> Result<(Buffer<'d>, [u32; 8]), String> {
    let data = upload(device, &image.bytes, image.bytes.len(), 4096)?;
    let descriptor = image.view.retargeted(data.va, tile::S_4KB).0;
    Ok((data, descriptor))
}

fn set_pointer(user: &mut [u32], slot: usize, base: u64) {
    user[slot] = base as u32;
    user[slot + 1] = (base >> 32) as u32;
}

impl SampledClosure {
    pub(super) fn mount<'d>(&self, device: &'d Device) -> Result<SampledBindings<'d>, String> {
        self.mount_extended(device, &[], 0x170)
    }

    pub(super) fn mount_extended<'d>(
        &self,
        device: &'d Device,
        constants_tail: &[u8],
        common_bytes: usize,
    ) -> Result<SampledBindings<'d>, String> {
        let mut constants_data = self.constants.to_vec();
        constants_data.extend_from_slice(constants_tail);
        let constants = upload(
            device,
            &constants_data,
            CONSTANTS_STRIDE * CONSTANTS_COUNT,
            8,
        )?;
        let records = upload(device, &self.records, RECORD_STRIDE * RECORD_COUNT, 8)?;

        let (gather, gather_descriptor) = mount_image(device, &self.gather)?;
        let table_records = self
            .sampled
            .last()
            .ok_or("volume seed has no material texture")?
            .slot as usize
            + 1;
        let mut table_data = vec![0; table_records * TABLE_STRIDE];
        let mut sources = Vec::with_capacity(self.sampled.len());
        for sample in &self.sampled {
            let (buffer, descriptor) = mount_image(device, &sample.image)?;
            let start = sample.slot as usize * TABLE_STRIDE;
            write_words(&mut table_data[start..start + TABLE_STRIDE], &descriptor);
            sources.push(buffer);
        }
        let table = upload(device, &table_data, table_data.len(), 16)?;

        let mut global_root = [0; 0x20];
        write_words(
            &mut global_root[0x10..],
            &self.table_view.rebase(table.va, table_records)?,
        );
        let global = upload(device, &global_root, global_root.len(), 8)?;

        let mut common_root = vec![0; common_bytes];
        write_words(
            &mut common_root[..0x10],
            &self.constants_view.rebase(constants.va, CONSTANTS_COUNT)?,
        );
        write_words(
            &mut common_root[0x60..0x70],
            &self.records_view.rebase(records.va, RECORD_COUNT)?,
        );
        write_words(&mut common_root[0x150..0x170], &gather_descriptor);
        let common = upload(device, &common_root, common_root.len(), 8)?;

        Ok(SampledBindings {
            global,
            common,
            data: [constants, records, gather, table],
            textures: sources,
        })
    }
}

/// Verifies both native shader lowering and the full exact sampled input footprint.
/// The reader supplies immutable ordered snapshots, rejecting reads with an invalid producer.
pub fn validate_complex(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    let plan = super::plan(request, shader, srt)?;
    super::lower(plan.program, shader)?;
    capture(request, srt, &plan, read)?;
    Ok(())
}

/// Executes a digest-authenticated sampled seed, using immutable ordered snapshots to
/// privately rebase all pointer roots and retaining each BO until fence completion.
pub fn execute_complex(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Vec<Output>, String> {
    let plan = super::plan(request, shader, srt)?;
    let shader = super::lower(plan.program, shader)?;
    let checked = capture(request, srt, &plan, read)?;
    let local = upload(device, &checked.local, LOCAL_STRIDE, 8)?;
    let sampled = checked.sampled.mount(device)?;

    let mut local_root = srt.bytes.to_vec();
    write_words(
        &mut local_root[..0x10],
        &checked.local_view.rebase(local.va, 1)?,
    );
    let mut outputs =
        super::native::bind_images(device, &plan.views.outputs, &mut local_root, None)?;
    let local_root = upload(device, &local_root, local_root.len(), 8)?;
    let mut user = request.user_data;
    let [global, common] = sampled.roots();
    set_pointer(&mut user, 0, global);
    set_pointer(&mut user, 2, common);
    set_pointer(&mut user, 4, local_root.va);

    let mut resources = sampled.buffers();
    resources.extend([&local, &local_root]);
    resources.extend(outputs.iter().map(|entry| &entry.buffer));
    super::native::submit(device, request, &shader, user.to_vec(), &resources)?;
    super::native::download_outputs(&mut outputs, &plan.views.outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_resources::Access;
    use std::{collections::BTreeMap, path::Path};

    type CaptureFiles = BTreeMap<String, (u64, Vec<u8>)>;

    fn load_capture(folder: &Path, request: &mut Request) -> CaptureFiles {
        let manifest = std::fs::read_to_string(folder.join("manifest.txt")).unwrap();
        let mut files = BTreeMap::new();
        let parse_hex =
            |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).unwrap();
        for line in manifest.lines() {
            let parts: Vec<_> = line.split_ascii_whitespace().collect();
            match parts.as_slice() {
                [user, value] if user.starts_with("COMPUTE_USER_DATA_") => {
                    let index = user["COMPUTE_USER_DATA_".len()..].parse::<usize>().unwrap();
                    request.user_data[index] = parse_hex(value) as u32;
                }
                [file, "VA", base, "size", size, "written", written] if size == written => {
                    files.insert(
                        (*file).to_string(),
                        (parse_hex(base), std::fs::read(folder.join(file)).unwrap()),
                    );
                }
                _ => (),
            }
        }
        files
    }

    fn validate_capture(folder: &Path, groups: u32, flags: u32) {
        let mut request = Request {
            groups: [16, 16, groups],
            threads: [4; 3],
            initiator: 0x41,
            rsrc1: 0x402c0205,
            rsrc2: 0x1390,
            rsrc3: 0,
            user_data: [0; 8],
        };
        let files = load_capture(folder, &mut request);
        assert_eq!(request.user_data[7], flags);
        let (_, shader) = &files["CS_709a45954a5d601a.bin"];
        let (address, local) = &files["volume-seed-local-srt.bin"];
        let srt = GuestSpan {
            guest_va: *address,
            bytes: local,
            access: Access::ReadOnly,
        };
        let mut seen = Vec::new();
        let first_slot =
            TSharp(words(&files["volume-seed-sampled-000001ac-tsharp.bin"].1)).base_field();
        let second_slot =
            TSharp(words(&files["volume-seed-sampled-00001076-tsharp.bin"].1)).base_field();
        let gather = TSharp(words(&files["volume-seed-gather-tsharp.bin"].1)).base_field();
        let read = |base: u64, output: &mut [u8]| -> Result<(), String> {
            if let Some((_, bytes)) = files
                .values()
                .find(|(addr, data)| *addr == base && data.len() == output.len())
            {
                output.copy_from_slice(bytes);
                return Ok(());
            }
            if base == files["volume-seed-record-00.bin"].0 && output.len() == 2 * RECORD_STRIDE {
                output[..RECORD_STRIDE].copy_from_slice(&files["volume-seed-record-00.bin"].1);
                output[RECORD_STRIDE..].copy_from_slice(&files["volume-seed-record-01.bin"].1);
                return Ok(());
            }
            // The first observed archive had only image prefixes. This exercises
            // its exact descriptor/scalar/record closure using authored backing bytes.
            if (base == gather && output.len() == 5_406_720)
                || ([first_slot, second_slot].contains(&base) && output.len() == 700_416)
            {
                output.fill(0x35);
                return Ok(());
            }
            Err(format!(
                "uncovered fixture read {base:#x}+{:#x}",
                output.len()
            ))
        };
        validate_complex(&request, shader, srt, |base, data| {
            seen.push((base, data.len()));
            read(base, data)
        })
        .unwrap();
        assert!(seen.contains(&(gather, 5_406_720)));
        assert!(seen.contains(&(first_slot, 700_416)));
        assert!(seen.contains(&(second_slot, 700_416)));
        assert_eq!(seen.len(), 12);
        let invalid = validate_complex(&request, shader, srt, |base, data| {
            if base == second_slot {
                return Err("sampled backing is absent".into());
            }
            read(base, data)
        });
        assert!(invalid.is_err());
    }

    #[test]
    #[ignore = "requires private volume seed descriptor/scalar captures"]
    fn preserves_exact_record_and_image_closure_for_flags_13_and_15() {
        let parent =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_VOLUME_CAPTURE").unwrap());
        validate_capture(&parent.join("compute-02-00104bf40198-0031"), 16, 15);
        validate_capture(&parent.join("compute-03-00104bf40198-0040"), 16, 13);
    }
    #[test]
    #[ignore = "requires private propagation inputs and complete sampled volume asset captures"]
    fn sampled_propagation_covers_the_captured_64_cube() {
        let parent =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_PROPAGATION_CAPTURE").unwrap());
        let assets =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_VOLUME_ASSET_CAPTURE").unwrap());
        let mut request = Request {
            groups: [16; 3],
            threads: [4; 3],
            initiator: 0x41,
            rsrc1: 0x402c02c9,
            rsrc2: 0x138c,
            rsrc3: 0,
            user_data: [0; 8],
        };
        let files = load_capture(&parent, &mut request);
        let local = &files["volume-propagate-local-scalars-before.bin"].1;
        assert_eq!(word(local, 4) & 1, 0);
        let origin = [0x78, 0x7c, 0x80].map(|offset| float(local, offset));
        let step = float(local, 0xa8);
        let srt = &files["volume-propagate-local-srt.bin"].1;
        let outputs = [(0xb0, 71), (0xd0, 13), (0xf0, 20)]
            .into_iter()
            .map(|(offset, format)| ImageView::from_srt(srt, offset, 64, format).unwrap())
            .collect::<Vec<_>>();
        let mut complete_assets = BTreeMap::new();
        for asset in ["gather", "sampled-000001ac", "sampled-00001076"] {
            let root = format!("volume-seed-{asset}");
            let descriptor = format!("{root}-tsharp.bin");
            let base = TSharp(words(&files[&descriptor].1)).base_field();
            let original_descriptor = std::fs::read(assets.join(descriptor)).unwrap();
            assert_eq!(files[&format!("{root}-tsharp.bin")].1, original_descriptor);
            let storage = std::fs::read(assets.join(format!("{root}-before.storage.bin"))).unwrap();
            assert!(storage.starts_with(&files[&format!("{root}-before.prefix.bin")].1));
            complete_assets.insert(base, storage);
        }
        let read = |base: u64, output: &mut [u8]| -> Result<(), String> {
            let first = &files["volume-seed-record-00.bin"];
            let second = &files["volume-seed-record-01.bin"];
            if base == first.0 && output.len() == 2 * RECORD_STRIDE {
                assert_eq!(second.0, first.0 + RECORD_STRIDE as u64);
                output[..RECORD_STRIDE].copy_from_slice(&first.1);
                output[RECORD_STRIDE..].copy_from_slice(&second.1);
                return Ok(());
            }
            let data = complete_assets
                .get(&base)
                .filter(|data| data.len() == output.len())
                .or_else(|| {
                    files.values().find_map(|(address, data)| {
                        (*address == base && data.len() == output.len()).then_some(data)
                    })
                });
            if let Some(data) = data {
                output.copy_from_slice(data);
                Ok(())
            } else {
                Err(format!(
                    "uncovered fixture read {base:#x}+{:#x}",
                    output.len()
                ))
            }
        };
        let captured = capture_sampled(&request, &outputs, origin, step, read).unwrap();
        assert_eq!(
            captured
                .sampled
                .iter()
                .map(|texture| texture.slot)
                .collect::<Vec<_>>(),
            [428, 4214]
        );
        assert!(matches!(
            capture_sampled(&request, &outputs, [f32::NAN, origin[1], origin[2]], step, read),
            Err(error) if error.contains("nonfinite")
        ));
    }
}
