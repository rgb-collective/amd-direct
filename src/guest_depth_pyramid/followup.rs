//! Two captured reductions that read and write separate levels of the same R32_FLOAT chain.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FollowupViews {
    pub allocation: Range<u64>,
    pub source: MipView,
    pub mips: Vec<MipView>,
}

struct FollowupPlan {
    views: FollowupViews,
    layout: tile::Layout,
    lowered: LoweredFollowup,
}

fn profile_level(words: [u32; 8], level: u32) -> Result<TSharp, String> {
    if words[1] & !0xff != 0xc160_0000
        || words[2..]
            != [
                0x007f_c0ff,
                0x9010_0204 | level * 0x11000,
                0,
                0x0070_0090,
                0,
                0,
            ]
    {
        return Err(format!(
            "depth-pyramid follow-up mip {level} differs from the captured R32_FLOAT view"
        ));
    }
    Ok(TSharp(words))
}

fn physical_mip(
    layout: &tile::Layout,
    base: u64,
    level: u32,
    extent: [u32; 2],
) -> Result<MipView, String> {
    let mip = &layout.mips[level as usize];
    let [pitch, rows] = extent.map(|dim| dim.next_multiple_of(8));
    let storage_bytes = u64::from(pitch) * u64::from(rows) * 4;
    if mip.in_tail
        || [mip.width, mip.height] != extent
        || [mip.pitch, mip.rows_padded] != [pitch, rows]
        || mip.size != storage_bytes
    {
        return Err(format!(
            "depth-pyramid follow-up mip {level} has unexpected tiled padding"
        ));
    }
    let data = range(base + mip.offset, storage_bytes, 256)?;
    Ok(MipView {
        level,
        extent,
        data,
    })
}

fn plan_followup(
    request: &Request,
    shader: &[u8],
    local_srt: GuestSpan<'_>,
) -> Result<FollowupPlan, String> {
    let lowered = lower_followup(request, shader)?;
    let root = span(
        local_srt,
        pointer(&request.user_data[2..]),
        LOCAL_SRT_BYTES,
        8,
    )?;
    let source_level = match lowered.program {
        FollowupProgram::E86d => 3,
        FollowupProgram::Shader3792 => 7,
    };
    let source_words = read_words(&local_srt.bytes[lowered.source_descriptor_offset..]);
    let source_view = profile_level(source_words, source_level)?;
    let base = source_view.base_field();
    let layout = image_layout(source_view, 10)?;
    if layout.total_size != OUTPUT_ALLOCATION_BYTES || layout.base_align != 256 {
        return Err(
            "depth-pyramid follow-up requires the captured shared R32_FLOAT allocation".into(),
        );
    }
    let allocation = range(base, layout.total_size, u64::from(layout.base_align))?;
    if root.start < allocation.end && allocation.start < root.end {
        return Err("depth-pyramid follow-up SRT overlaps its image".into());
    }
    let source_extent = lowered.stores[0].normalized_extent.map(|side| side * 2);
    let source = physical_mip(&layout, base, source_level, source_extent)?;
    let mut mips = Vec::with_capacity(lowered.stores.len());
    for (index, store) in lowered.stores.iter().enumerate() {
        let level = source_level + 1 + index as u32;
        let view = profile_level(
            read_words(&local_srt.bytes[store.descriptor_offset..]),
            level,
        )?;
        if view.base_field() != base {
            return Err(
                "depth-pyramid follow-up views must refer to the same measured allocation".into(),
            );
        }
        let mip = physical_mip(&layout, base, level, store.normalized_extent)?;
        let prior = mips.last().unwrap_or(&source);
        if mip.data.end > prior.data.start {
            return Err("depth-pyramid follow-up source and output mip ranges overlap".into());
        }
        mips.push(mip);
    }
    let views = FollowupViews {
        allocation,
        source,
        mips,
    };
    Ok(FollowupPlan {
        views,
        layout,
        lowered,
    })
}

/// Validate both measured dispatches and their ordered physical mip windows before execution.
pub fn validate_followup(
    request: &Request,
    shader: &[u8],
    local_srt: GuestSpan<'_>,
) -> Result<FollowupViews, String> {
    Ok(plan_followup(request, shader, local_srt)?.views)
}

fn read_mip(view: &MipView, before: GuestSpan<'_>) -> Result<Vec<u8>, String> {
    span(
        before,
        view.data.start,
        (view.data.end - view.data.start) as usize,
        256,
    )?;
    let [width, height] = view.extent;
    let format = tile::format(R32_FLOAT).ok_or("missing GFX10 R32_FLOAT format")?;
    // S_256B uses complete independent mip blocks, with identical texel offsets
    // relative to the start of each level as a standalone single-level image.
    let surface = tile::Surface::new_2d(tile::S_256B, format, width, height, 1, 1);
    let mut levels = tile::detile(&surface, before.bytes)?;
    let data = levels.pop().unwrap().data;
    if !normalized_depth(&data) {
        return Err("depth-pyramid follow-up requires normalized ordered source texels".into());
    }
    Ok(data)
}

fn crop_rows(padded: &[u8], stride: u32, [width, height]: [u32; 2]) -> Vec<u8> {
    padded
        .chunks_exact(stride as usize * 4)
        .take(height as usize)
        .flat_map(|row| &row[..width as usize * 4])
        .copied()
        .collect()
}

/// Run the measured follow-up shader against the completed preceding mip. Each output requires
/// its current whole physical span. Only valid texels are replaced, including on the
/// overdispatched final pass, and the caller publishes the resulting ranges after the fence.
pub fn execute_followup(
    device: &Device,
    request: &Request,
    shader: &[u8],
    local_srt: GuestSpan<'_>,
    source_tiled: GuestSpan<'_>,
    output_before: &[GuestSpan<'_>],
) -> Result<Vec<MipOutput>, String> {
    let plan = plan_followup(request, shader, local_srt)?;
    let mut reference_source = read_mip(&plan.views.source, source_tiled)?;
    if output_before.len() != plan.views.mips.len() {
        return Err("depth-pyramid follow-up requires every ordered output snapshot".into());
    }
    for (before, view) in output_before.iter().zip(&plan.views.mips) {
        span(
            *before,
            view.data.start,
            (view.data.end - view.data.start) as usize,
            256,
        )?;
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut source = NativeImage::new(device, plan.views.source.extent, Some(&reference_source))?;
    let mut outputs: Vec<_> = plan
        .lowered
        .stores
        .iter()
        .map(|store| NativeImage::new(device, store.dispatched_extent, None))
        .collect::<Result<_, _>>()?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, root.size, 16)?;
    let words = root.try_dwords()?;
    let input = plan.lowered.source_descriptor_offset / 4;
    words[input..input + 8].copy_from_slice(&source.descriptor);
    for (output, store) in outputs.iter().zip(&plan.lowered.stores) {
        let offset = store.descriptor_offset / 4;
        words[offset..offset + 8].copy_from_slice(&output.descriptor);
    }
    let user_data = vec![
        0,
        0,
        root.va as u32,
        (root.va >> 32) as u32,
        request.user_data[4],
        request.user_data[5],
    ];
    let mut buffers = vec![&root, &source.buffer];
    buffers.extend(outputs.iter().map(|image| &image.buffer));
    submit_depth_dispatch(
        device,
        &ring,
        request,
        &plan.lowered.shader,
        user_data,
        &buffers,
    )?;
    if source.checked_rows()? != reference_source {
        return Err("native depth-pyramid follow-up changed its read-only source".into());
    }
    let mut result = Vec::with_capacity(outputs.len());
    for (((native, store), view), before) in outputs
        .iter_mut()
        .zip(&plan.lowered.stores)
        .zip(plan.views.mips)
        .zip(output_before)
    {
        let dispatched = native.checked_rows()?;
        if !normalized_depth(&dispatched) {
            return Err(format!(
                "native depth-pyramid mip {} is incomplete",
                view.level
            ));
        }
        let visible = if store.dispatched_extent == view.extent {
            dispatched
        } else {
            crop_rows(&dispatched, store.dispatched_extent[0], view.extent)
        };
        if !min_reduction(&reference_source, &visible, view.extent) {
            return Err(format!(
                "native depth-pyramid mip {} differs from the expected minimum",
                view.level
            ));
        }
        let mut tiled_bytes = before.bytes.to_vec();
        write_mip(&plan.layout, &view, &visible, &mut tiled_bytes);
        reference_source = visible;
        result.push(MipOutput { view, tiled_bytes });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cropped_mip_replaces_only_texels_in_its_256_byte_block() {
        let format = tile::format(R32_FLOAT).unwrap();
        let layout = tile::Layout::new(&tile::Surface::new_2d(
            tile::S_256B,
            format,
            1024,
            512,
            1,
            10,
        ))
        .unwrap();
        let view = physical_mip(&layout, 0x200_0000, 8, [4, 2]).unwrap();
        assert_eq!(view.data, 0x200_0100..0x200_0200);
        let native = [0.5f32.to_le_bytes(); 64].concat();
        let visible = crop_rows(&native, 8, view.extent);
        assert_eq!(visible.len(), 32);
        let before = [0x7a; 256];
        let mut tiled = before;
        write_mip(&layout, &view, &visible, &mut tiled);
        assert_eq!(
            tiled.iter().zip(&before).filter(|(a, b)| a != b).count(),
            32
        );
        let read = read_mip(
            &view,
            GuestSpan {
                guest_va: view.data.start,
                bytes: &tiled,
                access: Access::ReadOnly,
            },
        )
        .unwrap();
        assert_eq!(read, visible);
    }

    #[test]
    #[ignore = "requires the two private Bti0Uf follow-up captures"]
    fn validates_actual_followup_descriptors_and_physical_mip_windows() {
        let root = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_DEPTH_FOLLOWUP_CAPTURE")
                .expect("AMD_DIRECT_DEPTH_FOLLOWUP_CAPTURE"),
        );
        let base = 0x107d230400;
        let levels = [
            (0x2d00, 0x8000),
            (0xd00, 0x2000),
            (0x500, 0x800),
            (0x300, 0x200),
            (0x200, 0x100),
            (0x100, 0x100),
            (0, 0x100),
        ];
        for (dir, file, address, groups, scales, source, limit) in [
            (
                "compute-00-00104bd80080-0c66",
                "CS_e86d8b83c44afaf7.bin",
                0x104bd84a90,
                [8, 4, 1],
                [0x3c80_0000, 0x3d00_0000],
                3,
                7,
            ),
            (
                "compute-01-00104bd80080-0c9a",
                "CS_37926200310d8b5d.bin",
                0x104bd849d0,
                [1, 1, 1],
                [0x3e80_0000, 0x3f00_0000],
                7,
                9,
            ),
        ] {
            let dir = root.join(dir);
            let shader = std::fs::read(dir.join(file)).unwrap();
            let mut srt = std::fs::read(dir.join("depth-pyramid-local-srt.bin")).unwrap();
            let request = Request {
                groups,
                threads: THREADS,
                initiator: 0x41,
                rsrc1: 0x402c_00c1,
                rsrc2: 0x98c,
                rsrc3: 0,
                user_data: [
                    0,
                    0,
                    address as u32,
                    (address >> 32) as u32,
                    scales[0],
                    scales[1],
                    0,
                    0,
                ],
            };
            let views = validate_followup(
                &request,
                &shader,
                GuestSpan {
                    guest_va: address,
                    bytes: &srt,
                    access: Access::ReadOnly,
                },
            )
            .unwrap();
            assert_eq!(views.allocation, base..base + OUTPUT_ALLOCATION_BYTES);
            for (index, view) in
                (source..=limit).zip(std::iter::once(&views.source).chain(&views.mips))
            {
                let (offset, bytes) = levels[(index - 3) as usize];
                assert_eq!(view.level, index);
                assert_eq!(view.data, base + offset..base + offset + bytes);
            }
            assert_eq!(views.mips.len(), (limit - source) as usize);
            if source == 3 {
                let data =
                    std::fs::read(dir.join("depth-pyramid-local-0010-before.storage.bin")).unwrap();
                let source = read_mip(
                    &views.source,
                    GuestSpan {
                        guest_va: views.source.data.start,
                        bytes: &data,
                        access: Access::ReadOnly,
                    },
                )
                .unwrap();
                assert_eq!(source.len(), 0x8000);
            }
            // An output at another level or allocation does not inherit the producer's proof.
            srt[OUTPUT_SLOTS[0]] ^= 1;
            assert!(
                validate_followup(
                    &request,
                    &shader,
                    GuestSpan {
                        guest_va: address,
                        bytes: &srt,
                        access: Access::ReadOnly
                    }
                )
                .is_err()
            );
        }
    }
}
