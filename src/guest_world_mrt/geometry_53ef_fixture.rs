//! CPU-only reference for the authentic renderer input archive.
use super::*;
use std::{fs, path::PathBuf};

struct CaptureProof;

fn word(bytes: &[u8], byte: usize) -> u32 {
    words::<1>(&bytes[byte..])[0]
}

impl Gs53efChecks for CaptureProof {
    fn check_mesh(&mut self, input: Gs53efMeshInput<'_>) -> Result<(), String> {
        assert_eq!(
            (input.mesh.len(), input.packed.len(), input.remap.len()),
            (0x120, 0x530, 0x8000)
        );
        assert_eq!((input.atlas_width, input.mask_rows), (256, 256));
        assert_eq!(word(input.list, 0), 0);
        assert_eq!(word(input.remap, 0), 0xffff0000);
        assert!(input.current.len() == 64 && input.previous.len() == 64);
        assert!(finite(&input.current[..48]) && finite(&input.previous[..48]));
        let clusters = word(input.mesh, 0) & 0x1ffff;
        let primitive_capacity = word(input.mesh, 4);
        let count = word(input.mesh, 12);
        let offsets = word(input.mesh, 16);
        let vertices = (count & 127) + 1;
        let triangles = ((count >> 7) & 127) + 1;
        assert_eq!((clusters, vertices, triangles), (1, 60, 32));
        let mesh_header = 12 + 16 * clusters as usize;
        let first_triangle = (offsets >> 16) | ((count << 1) & 0x10000);
        let first_vertex = (offsets & 0xffff) | ((count << 2) & 0x10000);
        assert!(first_triangle + triangles <= primitive_capacity);
        for tri in first_triangle..first_triangle + triangles {
            let indices = word(input.mesh, mesh_header + 4 * tri as usize);
            assert!(
                [0, 7, 14]
                    .into_iter()
                    .all(|bit| (indices >> bit & 127) < vertices)
            );
        }
        let index_start = mesh_header + 4 * primitive_capacity as usize + 2 * first_vertex as usize;
        for lane in 0..vertices as usize {
            let at = index_start + lane * 2;
            let pair = word(input.mesh, at & !3);
            let vertex = usize::from((pair >> ((at & 2) * 8)) as u16);
            for (slot, width) in [8usize, 4, 4, 4].into_iter().enumerate() {
                let packed_control = word(input.packed, 4 * slot);
                let stride = ((packed_control >> 3) & 60) as usize;
                let start = ((packed_control >> 7) & !3) as usize;
                assert!(stride >= width && start + vertex * stride + width <= input.packed.len());
                assert_eq!(packed_control & 15, [2, 6, 1, 8][slot]);
            }
        }
        println!(
            "original GS53EF mesh: {clusters} cluster, {vertices} vertices, {triangles} primitives"
        );
        Ok(())
    }

    fn select_decals(&mut self, input: Gs53efDecalInput<'_>) -> Result<Vec<u32>, String> {
        let current = word(input.wind, 0);
        let previous = word(input.wind, 0x2a8);
        assert_eq!((current, previous), (2, 2));
        assert_eq!(input.decals.len(), 0x240);
        let mut textures: Vec<_> = (0..current)
            .chain(previous..2 * previous)
            .map(|row| word(input.decals, row as usize * 0x90 + 0x8c))
            .collect();
        assert!(textures.iter().all(|&slot| slot < input.texture_slots));
        textures.sort_unstable();
        textures.dedup();
        assert_eq!(textures.len(), 2);
        println!("original GS53EF decal slots {textures:x?}");
        Ok(textures)
    }
}

#[test]
fn parses_actual_gs53ef_geometry_and_images() {
    let Some(directory) = std::env::var_os("GS53EF_FULL_CAPTURE") else {
        return;
    };
    let directory = PathBuf::from(directory);
    let mut images = Vec::new();
    for line in fs::read_to_string(directory.join("manifest.txt"))
        .unwrap()
        .lines()
    {
        let pieces: Vec<_> = line.split_whitespace().collect();
        if let [filename, "VA", address, "size", size, "written", saved] = pieces[..]
            && let Some(address) = address.strip_prefix("0x")
        {
            let address = u64::from_str_radix(address, 16).unwrap();
            if address >= 4096 && size == saved {
                let bytes = fs::read(directory.join(filename)).unwrap();
                assert_eq!(bytes.len(), size.parse::<usize>().unwrap());
                images.push((address, bytes));
            }
        }
    }
    let program = fs::read(directory.join("GS_53ef21894c7c1274.bin")).unwrap();
    let program: Vec<_> = program
        .chunks_exact(4)
        .map(|bytes| word(bytes, 0))
        .collect();
    let registers = fs::read(directory.join("shader-register-values.bin")).unwrap();
    let mut user = [0; 32];
    for write in registers.chunks_exact(8) {
        let offset = word(write, 0);
        if (0x8c..0x98).contains(&offset) {
            user[(offset - 0x8c) as usize] = word(write, 4);
        }
    }
    let args = fs::read(directory.join("indirect-draw-arguments-ordered.bin")).unwrap();
    let mut read = |_: ReadKind, address: u64, out: &mut [u8]| {
        let mut matched = false;
        for (start, bytes) in &images {
            if address >= *start && address + out.len() as u64 <= *start + bytes.len() as u64 {
                let offset = (address - start) as usize;
                let original = &bytes[offset..offset + out.len()];
                if matched && out != original {
                    return Err(format!("original recorded-byte conflict at {address:#x}"));
                }
                out.copy_from_slice(original);
                matched = true;
            }
        }
        if !matched {
            return Err(format!(
                "unrecorded original bytes {address:#x}+{:#x}",
                out.len()
            ));
        }
        Ok(())
    };
    let mut select = |record: u32, role, bound| {
        let slot = match role {
            WorldPaletteRow::List => record & 0x3ff,
            WorldPaletteRow::Entity => record,
            _ => panic!("unexpected GS53EF texture or list selector role"),
        };
        assert!(slot < bound);
        Ok(slot)
    };
    let (plan, actual_textures) = prepare_geometry(
        &program,
        &user,
        words(&args),
        0x10746e8880..0x10746e8880 + 132,
        &mut read,
        &mut CaptureProof,
        &mut select,
    )
    .unwrap();
    assert_eq!(plan.code.len(), 2620);
    assert_eq!(actual_textures.len(), 4);
    assert_eq!(
        actual_textures
            .iter()
            .map(|texture| texture.bytes.len())
            .collect::<Vec<_>>(),
        [1024, 5406720, 700416, 700416]
    );
    println!(
        "sealed GS53EF original inputs: {} ranges, {} sampled images",
        plan.inputs.len(),
        actual_textures.len()
    );
}
