//! The authenticated RG16_FLOAT tile-list follow-up. Both original programs take
//! the same local pointer and read only fixed, checked scalar and matrix windows.

use crate::gfx::DEPTH_STENCIL_PIXELS;
use crate::guest_mrt_shader::matches_shader;
use crate::isa::rdna2;

pub const GEOMETRY_DWORDS: usize = 64;
pub const STENCIL_GEOMETRY_DWORDS: usize = 148;
pub const PIXEL_DWORDS: usize = 72;
pub const PLANE_BYTES: usize = DEPTH_STENCIL_PIXELS * 4;
const GUEST_LIMIT: u64 = 1 << 48;
pub(crate) const SCALAR_BYTES: usize = 0x4c;
pub(crate) const MATRIX_OFFSET: usize = 0x1a0;
const ROOT_BYTES: usize = 0x18;
const MATRIX_BYTES: usize = 0x40;
const SCALAR_WINDOWS: [(usize, usize); 3] = [(0x10, 0x34), (0x38, 0x3c), (0x44, 0x4c)];
pub(crate) const STENCIL_ATTRIBUTE_WORDS: [u32; 3] = [0x2540, 0x31c60, 0x42020];
pub(crate) const STENCIL_VERTEX_STRIDE: usize = 24;
const STENCIL_VERTEX_BYTES: usize = 3 * STENCIL_VERTEX_STRIDE;
const GS_DIGEST: [u8; 32] = [
    0xff, 0x4e, 0x42, 0x08, 0x0f, 0x21, 0xb1, 0x76, 0xae, 0x02, 0xc9, 0xa0, 0x89, 0x15, 0x57, 0xe0,
    0x2c, 0x8b, 0x79, 0x2a, 0xa3, 0x3e, 0xd1, 0xa8, 0x30, 0x07, 0xa2, 0x95, 0xf9, 0xaf, 0x13, 0xa7,
];
const PS_DIGEST: [u8; 32] = [
    0x1e, 0x1e, 0x6c, 0x0f, 0xad, 0xf3, 0x6f, 0xe6, 0xa8, 0x21, 0x07, 0x2c, 0x76, 0xe3, 0x98, 0x2a,
    0x7a, 0xe6, 0x9f, 0x7e, 0x8e, 0xf0, 0x46, 0x82, 0xa0, 0x59, 0x3d, 0x7b, 0x36, 0x76, 0x0b, 0x6a,
];
const STENCIL_GS_DIGEST: [u8; 32] = [
    0x1d, 0x19, 0xf8, 0xd0, 0x78, 0xc1, 0x25, 0x74, 0x47, 0x9a, 0x87, 0x1b, 0x6d, 0xba, 0x3f, 0x22,
    0xd9, 0x73, 0x0d, 0x00, 0x87, 0x38, 0xba, 0x3d, 0xff, 0xc8, 0x7a, 0x3d, 0x09, 0x0e, 0xb7, 0x7a,
];

pub(crate) struct Inputs {
    pub(crate) scalars: [u8; SCALAR_BYTES],
    pub(crate) matrix: [u8; MATRIX_BYTES],
}

/// The verified original programs and complete immutable inputs for a draw.
pub struct Plan {
    pub(crate) geometry: Vec<u32>,
    pub(crate) pixel: Vec<u32>,
    pub(crate) scissor_band: u32,
    pub(crate) inputs: Inputs,
}

/// Guest resource roots for the three-vertex stencil rectlist.
pub struct StencilRoots {
    pub descriptors: u64,
    pub attributes: u64,
    pub pixel: u64,
}

/// The authenticated stencil programs and exact immutable vertex and pixel inputs.
pub struct StencilPlan {
    pub(crate) geometry: Vec<u32>,
    pub(crate) pixel: Vec<u32>,
    pub(crate) scissor_band: u32,
    pub(crate) records: u32,
    pub(crate) vertices: [u8; STENCIL_VERTEX_BYTES],
    pub(crate) inputs: Inputs,
}

impl Plan {
    /// Accept the shared GS/PS local address from the exact captured register shape.
    /// The reader supplies ordered immutable guest backing and rejects attachment,
    /// command-buffer and pending-write aliases.
    pub fn prepare(
        gs: &[u32],
        ps: &[u32],
        local: u64,
        scissor_band: u32,
        read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        if !matches!(scissor_band, 0 | 14..=64) {
            return Err("tile-list color scissor band is outside the captured range".into());
        }
        if !matches_shader(gs, GEOMETRY_DWORDS, GS_DIGEST)
            || !matches_shader(ps, PIXEL_DWORDS, PS_DIGEST)
        {
            return Err("tile-list color shader pair differs from the capture".into());
        }
        let geometry = rdna2::lower(gs)?;
        let pixel = rdna2::lower(ps)?;
        rdna2::verify(gs, &geometry)?;
        rdna2::verify(ps, &pixel)?;
        if (
            geometry.code.len(),
            geometry.vgprs,
            pixel.code.len(),
            pixel.vgprs,
        ) != (144, 8, 152, 9)
        {
            return Err("tile-list color native shader allocation differs from the capture".into());
        }
        Ok(Self {
            geometry: geometry.code,
            pixel: pixel.code,
            scissor_band,
            inputs: snapshot_inputs(local, &SCALAR_WINDOWS, read)?,
        })
    }
}

impl StencilPlan {
    /// Verify the original GS5295 and PS7913 with a reader scoped to completed
    /// and immutable guest ranges. The rectlist supplies vertex IDs 0, 1 and 2.
    pub fn prepare(
        gs: &[u32],
        ps: &[u32],
        roots: StencilRoots,
        scissor_band: u32,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        if !matches!(scissor_band, 0 | 14..=64)
            || !matches_shader(gs, STENCIL_GEOMETRY_DWORDS, STENCIL_GS_DIGEST)
            || !matches_shader(ps, PIXEL_DWORDS, PS_DIGEST)
        {
            return Err("unsupported tile-list stencil programs or scissor".into());
        }
        let geometry = rdna2::lower(gs)?;
        let pixel = rdna2::lower(ps)?;
        rdna2::verify(gs, &geometry)?;
        rdna2::verify(ps, &pixel)?;
        if (
            geometry.code.len(),
            geometry.vgprs,
            pixel.code.len(),
            pixel.vgprs,
        ) != (164, 12, 152, 9)
        {
            return Err(
                "tile-list stencil native shader allocation differs from the capture".into(),
            );
        }

        if !in_guest_range(roots.descriptors, 16, 16) || !in_guest_range(roots.attributes, 12, 8) {
            return Err("invalid tile-list stencil vertex roots".into());
        }
        let mut attributes = [0u8; 12];
        read(roots.attributes, &mut attributes)?;
        if attributes
            .chunks_exact(4)
            .zip(STENCIL_ATTRIBUTE_WORDS)
            .any(|(raw, word)| raw != word.to_le_bytes())
        {
            return Err("unsupported tile-list stencil vertex attribute formats".into());
        }
        let mut descriptor = [0u8; 16];
        read(roots.descriptors, &mut descriptor)?;
        let [lo, hi, records, flags] = std::array::from_fn(|i| {
            u32::from_le_bytes(descriptor[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let vertex_base = u64::from(lo) | (u64::from(hi & 0xffff) << 32);
        if hi >> 16 != STENCIL_VERTEX_STRIDE as u32
            || !(3..=0xaa).contains(&records)
            || flags != 0x5204
            || !in_guest_range(
                vertex_base,
                u64::from(records) * STENCIL_VERTEX_STRIDE as u64,
                16,
            )
        {
            return Err("unsupported tile-list stencil vertex stride, bounds, or flags".into());
        }
        let mut vertices = [0u8; STENCIL_VERTEX_BYTES];
        read(vertex_base, &mut vertices)?;
        for vertex in vertices.chunks_exact(STENCIL_VERTEX_STRIDE) {
            if vertex[..12]
                .chunks_exact(4)
                .any(|word| !f32::from_le_bytes(word.try_into().unwrap()).is_finite())
            {
                return Err("nonfinite tile-list stencil vertex position".into());
            }
        }
        Ok(Self {
            geometry: geometry.code,
            pixel: pixel.code,
            scissor_band,
            records,
            vertices,
            inputs: snapshot_inputs(roots.pixel, &SCALAR_WINDOWS[1..], read)?,
        })
    }
}

fn in_guest_range(address: u64, bytes: u64, align: u64) -> bool {
    address >= 4096 && address.is_multiple_of(align) && address <= GUEST_LIMIT - bytes
}

fn snapshot_inputs(
    local: u64,
    scalar_windows: &[(usize, usize)],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Inputs, String> {
    if !in_guest_range(local, ROOT_BYTES as u64, 8) {
        return Err("invalid tile-list color local address".into());
    }
    let mut root = [0u8; ROOT_BYTES];
    read(local, &mut root)?;

    let [base_lo, base_hi, records, flags] =
        std::array::from_fn(|i| u32::from_le_bytes(root[i * 4..i * 4 + 4].try_into().unwrap()));
    let scalar_base = u64::from(base_lo) | (u64::from(base_hi & 0xffff) << 32);
    // Scalar buffer instructions use byte offsets. Accept the established
    // nonswizzled byte-buffer encodings only when every load is in range.
    if !matches!(base_hi >> 16, 0 | 1)
        || !matches!(flags, 0x0000_5204 | 0x3000_5004 | 0x3101_6fac)
        || records < SCALAR_BYTES as u32
        || !in_guest_range(scalar_base, u64::from(records), 4)
    {
        return Err("tile-list color requires an in-bounds scalar byte V#".into());
    }

    let matrix_base = u64::from_le_bytes(root[0x10..ROOT_BYTES].try_into().unwrap());
    let matrix_end = (MATRIX_OFFSET + MATRIX_BYTES) as u64;
    if !in_guest_range(matrix_base, matrix_end, 4) {
        return Err("invalid tile-list color matrix pointer".into());
    }
    let matrix_start = matrix_base + MATRIX_OFFSET as u64;
    let mut windows = Vec::with_capacity(2 + scalar_windows.len());
    windows.extend([
        (local, local + ROOT_BYTES as u64),
        (matrix_start, matrix_base + matrix_end),
    ]);
    windows.extend(
        scalar_windows
            .iter()
            .map(|&(start, end)| (scalar_base + start as u64, scalar_base + end as u64)),
    );
    windows.sort_unstable();
    if windows.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err("tile-list color scalar, local or matrix windows overlap".into());
    }

    let mut scalars = [0u8; SCALAR_BYTES];
    for &(start, end) in scalar_windows {
        read(scalar_base + start as u64, &mut scalars[start..end])?;
    }
    let mut matrix = [0u8; MATRIX_BYTES];
    read(matrix_start, &mut matrix)?;
    Ok(Inputs { scalars, matrix })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_only_reached_immutable_windows() {
        let root = [
            0x5000u32,
            1 << 16,
            SCALAR_BYTES as u32,
            0x3000_5004,
            0x8000,
            0,
        ];
        let local = 0x4000;
        let capture = |root: [u32; 6], missing: Option<u64>| {
            let mut reads = Vec::new();
            let inputs = snapshot_inputs(local, &SCALAR_WINDOWS, |address, bytes| {
                reads.push((address, bytes.len()));
                if missing == Some(address) {
                    return Err("unavailable".into());
                }
                if address == local {
                    for (bytes, word) in bytes.chunks_exact_mut(4).zip(root) {
                        bytes.copy_from_slice(&word.to_le_bytes());
                    }
                } else {
                    bytes.fill(0xa5);
                }
                Ok(())
            });
            (inputs, reads)
        };

        let (inputs, windows) = capture(root, None);
        assert_eq!(
            windows,
            [
                (0x4000, 24),
                (0x5010, 0x24),
                (0x5038, 4),
                (0x5044, 8),
                (0x81a0, 64)
            ]
        );
        let inputs = inputs.unwrap();
        assert_eq!(inputs.scalars[0x38..0x3c], [0xa5; 4]);
        assert_eq!(inputs.scalars[0x34..0x38], [0; 4]);
        assert_eq!(inputs.matrix, [0xa5; 64]);
        assert!(capture(root, Some(0x5044)).0.is_err());

        for invalid in [
            [root[0], root[1], root[2] - 1, root[3], root[4], root[5]],
            [
                root[0],
                root[1] | 1 << 31,
                root[2],
                root[3],
                root[4],
                root[5],
            ],
            [root[0], root[1], root[2], root[3], 0x4e74, root[5]],
            [root[0], root[1], root[2], root[3], root[4], 1 << 16],
        ] {
            let (plan, reads) = capture(invalid, None);
            assert!(plan.is_err());
            assert_eq!(reads, [(local, ROOT_BYTES)]);
        }
    }
}
