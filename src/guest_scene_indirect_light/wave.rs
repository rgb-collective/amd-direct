use crate::isa::{self, rdna2};

const FIRST_DS: [u32; 8] = [
    0xd9380100, 0x00020023, 0xd9380302, 0x00060423, 0xd9380504, 0x000a0823, 0xd9340030, 0x00000c23,
];
const OUTPUT_LOAD: [u32; 5] = [0xf40c0001, 0xfa000010, 0xbf8cc07f, 0xf0200f28, 0x8000001c];

fn unique_offset(code: &[u32], words: &[u32]) -> Result<usize, String> {
    let mut offsets = code
        .windows(words.len())
        .enumerate()
        .filter_map(|(i, w)| (w == words).then_some(i));
    let offset = offsets
        .next()
        .ok_or("missing scene-light reduction boundary")?;
    if offsets.next().is_some() {
        return Err("ambiguous scene-light reduction boundary".into());
    }
    Ok(offset)
}

fn tail(pass: usize) -> Vec<u32> {
    // s8 is the lower clamp constant for V_MED3_F32. The 281C cross-row
    // permutation uses identity selectors in s9:s10 to implement lane XOR 16.
    let mut code = vec![0xbe8803ff, 0xc77fe000];
    let offsets: &[u32] = if pass == 0 {
        code.extend([0xbe8903ff, 0x76543210, 0xbe8a03ff, 0xfedcba98]);
        &[16, 8, 4, 2, 1]
    } else {
        &[8, 4, 2, 1]
    };
    for &offset in offsets {
        for field in 0..14 {
            if offset == 16 {
                // v_permlanex16_b32 v40, v[field], s9, s10.
                code.extend([0xd7780028, 0x00281300 | field]);
            } else {
                // v_mov_b32_dpp v40, v[field] row_xmask:offset, all rows and banks.
                code.extend([0x7e5002fa, 0xff096000 | offset << 8 | field]);
            }
            // Widen the low halves, add and clamp, and round back to half.
            code.extend([
                0x7e521700 | field,
                0x7e541728,
                0x06525529,
                0xd5570029,
                0x002252ff,
                0x477fe000,
                0x7e521529,
            ]);
            // Repeat for the high halves, then repack the two coefficients.
            code.extend([
                0x2c540090 | field << 9,
                0x2c565090,
                0x7e54172a,
                0x7e56172b,
                0x0654572a,
                0xd557002a,
                0x002254ff,
                0x477fe000,
                0x7e54152a,
                0x365252ff,
                0x0000ffff,
                0xd7460000 | field,
                0x04a5212a,
            ]);
        }
    }
    // Original writer masks {0,32} or {0,16,32,48}, followed by the seven
    // original image_store layer coordinates. v28:v29 still hold pixel XY.
    if pass == 0 {
        code.push(0xbeea0381);
    } else {
        code.extend([0xbeea03ff, 0x00010001]);
    }
    code.extend([
        0xbeeb036a, 0xbefe046a, 0x7e3c0280, 0x7e3e0281, 0x7e400282, 0x7e200283, 0x7e1c0284,
        0x7e1e0285, 0x7e220286,
    ]);
    code
}

pub(super) fn replace(pass: usize, mut lowered: rdna2::Lowered) -> Result<Vec<u32>, String> {
    let native = &lowered.code;
    let start = unique_offset(native, &FIRST_DS)?;
    let end = unique_offset(native, &OUTPUT_LOAD)?;
    let expected = [(0x1bb8 - 0x784) / 4, (0x17d0 - 0x7a0) / 4][pass];
    if start.checked_add(expected) != Some(end)
        || lowered.vgprs != 41
        || lowered.mads != 25
        || lowered.branches != 1
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
        || !lowered.islands.is_empty()
    {
        return Err("unexpected native scene-light reduction shape".into());
    }
    let (prefix, error) = isa::decode(&native[..start]);
    let branches: Vec<_> = prefix
        .iter()
        .filter(|(_, i)| isa::layout::is_branch(i))
        .collect();
    if error.is_some() || branches.len() != 1 {
        return Err("invalid native scene-light prefix".into());
    }
    let (pc, branch) = branches[0];
    let target = *pc as isize + 1 + branch.get("simm16") as u16 as i16 as isize;
    if target < 0 || target as usize >= start {
        return Err("native scene-light branch reaches replaced arithmetic".into());
    }
    // The digest-checked prefix packs 56 bytes per lane with full EXEC. A
    // lower survivor reads the exact same partner and field order at each
    // XOR step as the LDS tree. The two shaders use only v40:v43 as temporaries
    // and preserve the translated prefix and typed image stores byte for byte.
    lowered.code.splice(start..end, tail(pass));
    Ok(lowered.code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn encoding_matches_the_raphael_tested_tails() {
        let expected = [
            "3ef609d72cacc41310f9f50874a98b091d0d0e80d4f48d4dc86e81d314608992",
            "84dcf4ea9186482e372141a99058ba6666a564b5a19c5aa169c696dccbaf3665",
        ];
        for (pass, expected) in expected.into_iter().enumerate() {
            let payload: Vec<_> = tail(pass).into_iter().flat_map(u32::to_le_bytes).collect();
            assert_eq!(format!("{:x}", Sha256::digest(payload)), expected);
        }
    }
}
