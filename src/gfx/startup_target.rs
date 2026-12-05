//! Guarded linear color storage for the captured typed fullscreen draws.

use super::{ColorTargetFormat, LinearColorTarget, depth_stencil, graphics_ring};
use crate::amdgpu::{Buffer, Device};

const INITIAL_BYTE: u8 = 0xa5;

/// Native linear render target for the three measured startup triangle attachments.
/// Logical pixels and row padding start with a contrasting byte pattern.
pub struct NativeStartupTarget<'d> {
    pub(super) layout: LinearColorTarget,
    pub(super) buffer: Buffer<'d>,
}

impl<'d> NativeStartupTarget<'d> {
    pub fn new(
        device: &'d Device,
        format: ColorTargetFormat,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let layout = startup_layout(format, [width, height])?;
        graphics_ring(device)?;
        let bytes = layout.byte_size() as usize;
        let mut buffer = depth_stencil::guarded_plane(device, bytes, 256)?;
        buffer.try_bytes()?[..bytes].fill(INITIAL_BYTE);
        Ok(Self { layout, buffer })
    }

    /// Copy top-down raw native pixels after the draw completes. The render-target
    /// pitch and trailing guard stay private. Discard the target after a failed draw.
    pub fn readback(&mut self) -> Result<Vec<u8>, String> {
        let bytes = self.layout.byte_size() as usize;
        let storage = depth_stencil::guarded_payload(self.buffer.try_bytes()?, bytes)?;
        read_rows(&self.layout, storage)
    }
}

fn startup_layout(
    format: ColorTargetFormat,
    [width, height]: [u32; 2],
) -> Result<LinearColorTarget, String> {
    match (format, width, height) {
        (ColorTargetFormat::R8Unorm, 64, 64)
        | (ColorTargetFormat::Rg16Float, 512, 512)
        | (ColorTargetFormat::R16Unorm, 2048, 2048) => {
            LinearColorTarget::new(width, height, format)
        }
        _ => Err("unsupported fullscreen startup target format or extent".into()),
    }
}

fn read_rows(layout: &LinearColorTarget, storage: &[u8]) -> Result<Vec<u8>, String> {
    if storage.len() as u64 != layout.byte_size() {
        return Err("fullscreen startup target has incomplete linear storage".into());
    }
    let logical = (layout.width * layout.format.bytes_per_pixel()) as usize;
    let mut packed = Vec::with_capacity(logical * layout.height as usize);
    for (y, row) in storage
        .chunks_exact(layout.row_pitch() as usize)
        .enumerate()
    {
        let (pixels, padding) = row.split_at(logical);
        if padding.iter().any(|&byte| byte != INITIAL_BYTE) {
            return Err(format!("fullscreen startup target changed row {y} padding"));
        }
        packed.extend_from_slice(pixels);
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pm4::Stream;

    #[test]
    fn captured_startup_formats_encode_their_channel_route_and_physical_pitch() {
        for (format, extent, info, pitch, size, dimensions) in [
            (
                ColorTargetFormat::R8Unorm,
                [64; 2],
                0x8004,
                256,
                0x4000,
                0x003f_c03f,
            ),
            (
                ColorTargetFormat::Rg16Float,
                [512; 2],
                0x40714,
                2048,
                0x10_0000,
                0x007f_c1ff,
            ),
            (
                ColorTargetFormat::R16Unorm,
                [2048; 2],
                0x800c,
                4096,
                0x80_0000,
                0x01ff_c7ff,
            ),
        ] {
            let layout = startup_layout(format, extent).unwrap();
            assert_eq!(layout.row_pitch(), pitch);
            assert_eq!(layout.byte_size(), size);
            let mut stream = Stream::default();
            assert!(layout.bind_at(&mut stream, 0, 0x1000, size - 1).is_err());
            assert!(stream.dw.is_empty());
            layout.bind_at(&mut stream, 0, 0x1000, size).unwrap();
            assert_eq!(stream.dw[6], info);
            assert_eq!(stream.dw[14..16], [0x325, 0]); // DCC backing absent
            assert_eq!(
                stream.dw[28..34],
                [
                    0xc001_6900,
                    0x3b0,
                    dimensions,
                    0xc001_6900,
                    0x3b8,
                    0x0d00_0000
                ]
            );
        }
        assert!(startup_layout(ColorTargetFormat::A8Unorm, [64; 2]).is_err());
        assert!(startup_layout(ColorTargetFormat::R8Unorm, [512; 2]).is_err());
        assert!(startup_layout(ColorTargetFormat::Rg16Float, [256; 2]).is_err());
        assert!(startup_layout(ColorTargetFormat::R16Unorm, [1024; 2]).is_err());
    }

    #[test]
    fn r8_readback_packs_rows_and_checks_padding() {
        let layout = startup_layout(ColorTargetFormat::R8Unorm, [64; 2]).unwrap();
        let mut padded = vec![INITIAL_BYTE; layout.byte_size() as usize];
        for (y, row) in padded.chunks_exact_mut(256).enumerate() {
            row[..64].fill(y as u8);
        }
        let actual = read_rows(&layout, &padded).unwrap();
        assert_eq!(actual.len(), 4096);
        for (y, row) in actual.chunks_exact(64).enumerate() {
            assert!(row.iter().all(|&value| value == y as u8));
        }
        assert!(read_rows(&layout, &padded[..padded.len() - 1]).is_err());
        padded[256 + 64] ^= 1;
        assert!(
            read_rows(&layout, &padded)
                .unwrap_err()
                .contains("row 1 padding")
        );
    }
}
