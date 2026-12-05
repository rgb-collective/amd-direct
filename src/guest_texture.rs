//! Native sampler storage for RGBA8 render targets, uncompressed planes, and block-compressed
//! mip chains on GFX1036.
//!
//! The producer identifies the guest target and supplies either its resolved texels or the
//! captured guest storage. The supplied address and extent must match the T#. The native
//! descriptor describes either a linear copy or the same standard tile layout, with the
//! original format and component selectors. DCC metadata is excluded from native copies.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::gfx::graphics_ring;
use crate::tile::{self, Format, Layout, Surface};
use std::borrow::Cow;

/// A texture descriptor: eight dwords (SQ_IMG_RSRC_WORD0..7 of GFX10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TSharp(pub [u32; 8]);

impl TSharp {
    /// All zero, or no base address: the slot is not bound.
    pub fn is_null(&self) -> bool {
        self.base_field() == 0
    }
    /// The 40-bit base address field as an address (words 0 and 1 bits 7:0, shifted left by 8).
    /// For a surface in an X mode its low byte is the pipe-bank XOR, not address bits.
    pub fn base_field(&self) -> u64 {
        (((self.0[1] & 0xff) as u64) << 32 | self.0[0] as u64) << 8
    }
    pub fn format(&self) -> u32 {
        self.0[1] >> 20 & 0x1ff
    }
    pub fn width(&self) -> u32 {
        (self.0[1] >> 30 | (self.0[2] & 0xfff) << 2) + 1
    }
    pub fn height(&self) -> u32 {
        (self.0[2] >> 14 & 0x3fff) + 1
    }
    pub fn dst_sel(&self) -> u32 {
        self.0[3] & 0xfff
    }
    pub fn base_level(&self) -> u32 {
        self.0[3] >> 12 & 0xf
    }
    pub fn last_level(&self) -> u32 {
        self.0[3] >> 16 & 0xf
    }
    pub fn tile_mode(&self) -> u32 {
        self.0[3] >> 20 & 0x1f
    }
    /// 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array, 14 and 15 multisampled.
    pub fn ty(&self) -> u32 {
        self.0[3] >> 28
    }
    /// Last depth plane of a 3D texture, last layer of an array or cube.
    pub fn depth(&self) -> u32 {
        self.0[4] & 0x1fff
    }
    pub fn base_array(&self) -> u32 {
        self.0[4] >> 16 & 0x1fff
    }
    pub fn max_mip(&self) -> u32 {
        self.0[5] >> 4 & 0xf
    }
    pub fn compression_en(&self) -> bool {
        self.0[6] >> 21 & 1 != 0
    }

    /// The same descriptor over a copy of the texture at `base` in tile mode `mode`: base
    /// address and SW_MODE replaced, WRITE_COMPRESS_ENABLE and COMPRESSION_EN cleared (the
    /// copy has no metadata surface), every other field kept.
    pub fn retargeted(&self, base: u64, mode: u32) -> TSharp {
        let mut w = self.0;
        w[0] = (base >> 8) as u32;
        w[1] = w[1] & !0xff | (base >> 40) as u32 & 0xff;
        w[3] = w[3] & !(0x1f << 20) | (mode & 0x1f) << 20;
        w[6] &= !(3 << 20);
        TSharp(w)
    }

    /// The texture's memory layout as the descriptor gives it. `levels` is the number of stored
    /// levels, `layers` the number of stored layers where that is more than the view's last.
    pub fn surface(&self, format: &Format, levels: u32, layers: u32) -> Result<Surface, String> {
        let (w, h, mode) = (self.width(), self.height(), self.tile_mode());
        let layers = layers.max(self.depth() + 1);
        let mut s = match self.ty() {
            8 => Surface::new_2d(mode, format, w, 1, 1, levels),
            9 => Surface::new_2d(mode, format, w, h, 1, levels),
            10 => Surface::new_3d(mode, format, w, h, self.depth() + 1, levels),
            11 | 13 => Surface::new_2d(mode, format, w, h, layers, levels),
            12 => Surface::new_2d(mode, format, w, 1, layers, levels),
            14 | 15 => return Err("multisampled".into()),
            t => return Err(format!("T# type {t}")),
        };
        if x_mode(mode) {
            s.pipe_bank_xor = self.0[0] & 0xff;
        }
        Layout::new(&s)?;
        Ok(s)
    }
}

fn x_mode(mode: u32) -> bool {
    matches!(mode, tile::Z_X_64KB | tile::R_X_64KB)
}

const R8_UNORM: u32 = 1;
const R16_UNORM: u32 = 7;
const R_PLANE_SELECTORS: u32 = 0x204;
const RG_PLANE_SELECTORS: u32 = 0x22c;
const R32_FLOAT: u32 = 22;
const RG16_UNORM: u32 = 23;
const RGBA8_UNORM: u32 = 56;
const RGBA8_SRGB: u32 = 130;
const BC1_UNORM: u32 = 169;
const BC1_SRGB: u32 = 170;
const BC3_UNORM: u32 = 173;
const BC3_SRGB: u32 = 174;
const BC4_UNORM: u32 = 175;
const BC5_UNORM: u32 = 177;
const BC7_UNORM: u32 = 181;
const BC7_SRGB: u32 = 182;
const IDENTITY_SELECTORS: u32 = 0xfac;
const RGBA16_FLOAT: u32 = 71;
const TEXTURE_3D: u32 = 10;
const TEXTURE_2D: u32 = 9;
const TEXTURE_2D_ARRAY: u32 = 13;
const RESOURCE_LEVEL: u32 = 1 << 31;
const DCC_FIELDS: u32 = 0xff << 24 | 3 << 20;
const MAX_MIP_FIELD: u32 = 0xf << 4;
const PERF_MOD_FIELD: u32 = 7 << 20;
const CORNER_SAMPLES: u32 = 1 << 23;
const MAX_TEXTURE_BYTES: u64 = 64 * 1024 * 1024;
const ADDRESS_LIMIT: u64 = 1 << 48;
const RGBA_BYTES: usize = 4;

pub enum PixelSource<'a> {
    /// Tightly packed raw RGBA8 texels from a verified producer readback. RGBA8 sRGB views use
    /// the same storage bytes and apply their conversion in the sampler.
    ResolvedRgba8(&'a [u8]),
    /// Readable texel storage in the T#'s original PS5 layout, with no DCC metadata.
    GuestTiled(&'a [u8]),
}

/// Provenance accompanying the pixel data. The address is the underlying guest allocation's
/// base. For X modes the descriptor's pipe/bank XOR is encoded separately in its base field.
pub struct TargetSource<'a> {
    pub guest_base: u64,
    pub width: u32,
    pub height: u32,
    pub pixels: PixelSource<'a>,
}

pub struct TextureUpload<'a> {
    descriptor: TSharp,
    bytes: Cow<'a, [u8]>,
    row_pitch: u32,
    native_mode: u32,
    base_alignment: u32,
}

pub struct NativeTexture<'d> {
    pub buffer: Buffer<'d>,
    pub descriptor: [u32; 8],
}

impl<'a> TextureUpload<'a> {
    /// Prepares native storage for one 2D RGBA8_UNORM or RGBA8_SRGB mip on Raphael.
    pub fn new(guest_tsharp: [u32; 8], source: TargetSource<'a>) -> Result<Self, String> {
        let guest = TSharp(guest_tsharp);
        let (guest_layout, native_layout) =
            rgba8_layouts(guest, source.guest_base, [source.width, source.height])?;
        let surface = &guest_layout.surface;
        let row_pitch = native_layout.mips[0].pitch * RGBA_BYTES as u32;
        let bytes = match source.pixels {
            PixelSource::ResolvedRgba8(data) => {
                pack_rows(data, source.width, source.height, row_pitch)?
            }
            PixelSource::GuestTiled(data) => {
                if guest.0[6] & DCC_FIELDS != 0 || guest.0[7] != 0 {
                    return Err("captured texture bytes have unresolved DCC metadata".into());
                }
                if guest.0[4] & 0x3fff != 0 {
                    return Err("captured texture uses an unsupported custom pitch".into());
                }
                if data.len() as u64 > guest_layout.total_size {
                    return Err("captured tile bytes exceed the guest texture layout".into());
                }
                let (_, linear) = tile::retile(surface, data, tile::LINEAR)?;
                Cow::Owned(linear)
            }
        };

        Ok(Self {
            descriptor: guest,
            bytes,
            row_pitch,
            native_mode: tile::LINEAR,
            base_alignment: native_layout.base_align,
        })
    }

    /// Validates a resolved texture's guest view before its producer has run.
    pub fn validate_rgba8_layout(
        guest_tsharp: [u32; 8],
        guest_base: u64,
        extent: [u32; 2],
    ) -> Result<(), String> {
        rgba8_layouts(TSharp(guest_tsharp), guest_base, extent).map(|_| ())
    }

    /// Prepares one uncompressed linear R8_UNORM plane with the captured component selectors.
    /// The source must supply the complete original linear storage, including row padding.
    pub fn new_linear_r8(guest_tsharp: [u32; 8], source: TargetSource<'a>) -> Result<Self, String> {
        let guest = TSharp(guest_tsharp);
        check_2d_view(guest)?;
        if guest.format() != R8_UNORM
            || guest.tile_mode() != tile::LINEAR
            || guest.dst_sel() != R_PLANE_SELECTORS
            || guest.0[3] >> 25 & 7 != 0
            || guest.0[4] != 0
        {
            return Err(
                "R8 plane requires linear R8_UNORM with standard pitch and R/0/0/1 selectors"
                    .into(),
            );
        }
        if guest.0[6] != 0 || guest.0[7] != 0 {
            return Err("R8 plane requires uncompressed storage with no texture metadata".into());
        }
        let PixelSource::GuestTiled(data) = source.pixels else {
            return Err("R8 plane requires captured guest storage".into());
        };
        let format = tile::format(R8_UNORM).ok_or("R8 format is missing from the tile table")?;
        let layout = source_layout(
            guest,
            format,
            source.guest_base,
            [source.width, source.height],
        )?;
        if layout.total_size > MAX_TEXTURE_BYTES {
            return Err("sampled R8 plane exceeds the 64 MiB texture budget".into());
        }
        if data.len() as u64 != layout.total_size {
            return Err(format!(
                "captured R8 plane requires exactly {} bytes",
                layout.total_size
            ));
        }
        Ok(Self {
            descriptor: guest,
            bytes: Cow::Borrowed(data),
            row_pitch: layout.mips[0].pitch,
            native_mode: tile::LINEAR,
            base_alignment: layout.base_align,
        })
    }

    /// Returns the full physical capture size for a supported standard-tiled 2D plane.
    pub fn standard_uncompressed_capture_bytes(
        guest_tsharp: [u32; 8],
        guest_base: u64,
        extent: [u32; 2],
    ) -> Result<u64, String> {
        standard_uncompressed_layout(TSharp(guest_tsharp), guest_base, extent)
            .map(|layout| layout.total_size)
    }

    /// Uploads one standard-tiled R32_FLOAT or RG16_UNORM mip, including its tile padding.
    pub fn new_standard_uncompressed(
        guest_tsharp: [u32; 8],
        source: TargetSource<'a>,
    ) -> Result<Self, String> {
        let guest = TSharp(guest_tsharp);
        let layout =
            standard_uncompressed_layout(guest, source.guest_base, [source.width, source.height])?;
        let PixelSource::GuestTiled(data) = source.pixels else {
            return Err("standard tiled plane requires captured guest storage".into());
        };
        if data.len() as u64 != layout.total_size {
            return Err(format!(
                "standard tiled plane requires exactly {} captured bytes",
                layout.total_size
            ));
        }
        Ok(Self {
            descriptor: guest,
            bytes: Cow::Borrowed(data),
            row_pitch: layout.mips[0].pitch * layout.surface.bytes,
            native_mode: layout.surface.mode,
            base_alignment: layout.base_align,
        })
    }

    /// Returns the complete backing size for a checked standard-tiled 2D array.
    pub fn standard_array_capture_bytes(
        guest_tsharp: [u32; 8],
        guest_base: u64,
        extent: [u32; 2],
    ) -> Result<u64, String> {
        standard_array_layout(TSharp(guest_tsharp), guest_base, extent)
            .map(|layout| layout.total_size)
    }

    /// Binds directly compatible standard tiling across all original layers
    /// and mips. The backing must include all layers and their tile padding.
    pub fn new_standard_array(
        guest_tsharp: [u32; 8],
        source: TargetSource<'a>,
    ) -> Result<Self, String> {
        let guest = TSharp(guest_tsharp);
        let layout =
            standard_array_layout(guest, source.guest_base, [source.width, source.height])?;
        let PixelSource::GuestTiled(data) = source.pixels else {
            return Err("standard tiled array requires captured guest storage".into());
        };
        if data.len() as u64 != layout.total_size {
            return Err(format!(
                "standard tiled array requires exactly {} captured bytes",
                layout.total_size
            ));
        }
        Ok(Self {
            descriptor: guest,
            bytes: Cow::Borrowed(data),
            row_pitch: layout.mips[0].pitch * layout.surface.bytes,
            native_mode: layout.surface.mode,
            base_alignment: layout.base_align,
        })
    }

    /// Number of bytes to capture from the guest BC7 allocation base. The range covers
    /// every mip in the view, including its complete compressed tail and tile padding.
    pub fn bc7_capture_bytes(
        guest_tsharp: [u32; 8],
        guest_base: u64,
        extent: [u32; 2],
    ) -> Result<u64, String> {
        bc7_layout(TSharp(guest_tsharp), guest_base, extent).map(|(_, capture_bytes)| capture_bytes)
    }

    /// Uploads a 2D BC7 UNORM or SRGB view with 4 KiB or 64 KiB standard tiling.
    /// A complete allocation can be reused directly. For a view that excludes
    /// higher-resolution mips, a capture may stop after the last visible tile.
    /// The skipped mips still occupy their original addresses in the native layout.
    pub fn new_bc7_packed(
        guest_tsharp: [u32; 8],
        source: TargetSource<'a>,
    ) -> Result<Self, String> {
        if !matches!(TSharp(guest_tsharp).format(), BC7_UNORM | BC7_SRGB) {
            return Err("BC7 upload requires a BC7 format".into());
        }
        Self::new_block_compressed(guest_tsharp, source)
    }

    /// Number of checked guest bytes reachable through a supported compressed view.
    pub fn block_compressed_capture_bytes(
        guest_tsharp: [u32; 8],
        guest_base: u64,
        extent: [u32; 2],
    ) -> Result<u64, String> {
        block_compressed_layout(TSharp(guest_tsharp), guest_base, extent)
            .map(|(_, capture_bytes)| capture_bytes)
    }

    /// Uploads a supported standard-tiled compressed view, preserving its format and mip bounds.
    pub fn new_block_compressed(
        guest_tsharp: [u32; 8],
        source: TargetSource<'a>,
    ) -> Result<Self, String> {
        let guest = TSharp(guest_tsharp);
        let layout =
            block_compressed_layout(guest, source.guest_base, [source.width, source.height])?;
        Self::from_block_compressed_layout(guest, source, layout)
    }

    pub(crate) fn world_bc1_capture_bytes(
        guest: TSharp,
        guest_base: u64,
        extent: [u32; 2],
    ) -> Result<u64, String> {
        world_bc1_layout(guest, guest_base, extent).map(|(_, bytes)| bytes)
    }

    pub(crate) fn new_world_bc1(guest: TSharp, source: TargetSource<'a>) -> Result<Self, String> {
        let layout = world_bc1_layout(guest, source.guest_base, [source.width, source.height])?;
        Self::from_block_compressed_layout(guest, source, layout)
    }

    pub(crate) fn world_scene_plane_capture_bytes(guest: TSharp) -> Result<u64, String> {
        world_scene_plane_layout(guest, guest.base_field(), [guest.width(), guest.height()])
            .map(|layout| layout.total_size)
    }

    pub(crate) fn new_world_scene_plane(guest: TSharp, source: TargetSource<'a>) -> Result<Self, String> {
        let layout = world_scene_plane_layout(guest, source.guest_base, [source.width, source.height])?;
        let PixelSource::GuestTiled(data) = source.pixels else {
            return Err("world scene image requires original tiled storage".into());
        };
        if data.len() as u64 != layout.total_size {
            return Err(format!("world scene image needs {} captured bytes", layout.total_size));
        }
        Ok(Self {
            descriptor: guest,
            bytes: Cow::Borrowed(data),
            row_pitch: layout.mips[0].pitch * layout.surface.bytes,
            native_mode: layout.surface.mode,
            base_alignment: layout.base_align,
        })
    }

    fn from_block_compressed_layout(
        guest: TSharp,
        source: TargetSource<'a>,
        (layout, capture_bytes): (Layout, u64),
    ) -> Result<Self, String> {
        let PixelSource::GuestTiled(data) = source.pixels else {
            return Err("block-compressed upload requires captured texture storage".into());
        };
        let bytes = match data.len() as u64 {
            size if size == layout.total_size => Cow::Borrowed(data),
            size if size == capture_bytes => {
                let mut bytes = vec![0; layout.total_size as usize];
                bytes[..data.len()].copy_from_slice(data);
                Cow::Owned(bytes)
            }
            _ => {
                return Err(format!(
                    "block-compressed view requires {capture_bytes} captured bytes or its complete {}-byte allocation",
                    layout.total_size
                ));
            }
        };
        Ok(Self {
            descriptor: guest,
            bytes,
            row_pitch: layout.mips[0].pitch * layout.surface.bytes,
            native_mode: layout.surface.mode,
            base_alignment: layout.base_align,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn row_pitch(&self) -> u32 {
        self.row_pitch
    }

    /// Encodes the prepared view against a host BO with a checked base and sufficient storage.
    pub fn descriptor_at(&self, address: u64, bo_size: u64) -> Result<[u32; 8], String> {
        let bytes = self.bytes.len() as u64;
        if address == 0
            || !address.is_multiple_of(u64::from(self.base_alignment))
            || address
                .checked_add(bytes)
                .is_none_or(|end| end > ADDRESS_LIMIT)
            || bo_size < bytes
        {
            return Err(
                "native texture BO requires an aligned 48-bit base and complete storage".into(),
            );
        }
        let mut words = self.descriptor.retargeted(address, self.native_mode).0;
        // GFX10.3 sampled view with no custom pitch, linked metadata or GPU
        // counters. Preserve sizes, selectors, mips, and the checked array range.
        words[1] &= !(1 << 29);
        words[2] = words[2] & (0xfff | 0x3fff << 14) | RESOURCE_LEVEL;
        if self.descriptor.ty() != TEXTURE_2D_ARRAY {
            words[4] = 0;
        }
        words[5] = (words[5] & (CORNER_SAMPLES | MAX_MIP_FIELD)) | 4 << 20;
        words[6] = 0;
        words[7] = 0;
        Ok(words)
    }

    /// Allocates and uploads the native sampler BO. Include its buffer in the draw's BO list.
    pub fn bind<'d>(&self, device: &'d Device) -> Result<NativeTexture<'d>, String> {
        graphics_ring(device)?;
        let buffer = device.alloc_initialized(&self.bytes, DOMAIN_GTT)?;
        let descriptor = self.descriptor_at(buffer.va, buffer.size)?;
        Ok(NativeTexture { buffer, descriptor })
    }

    /// Like `bind`, but borrowed texels that are whole pages (a producer's full-resolution
    /// image) are sampled in place: copying a 3840 x 2160 source into a fresh BO for every draw
    /// costs more than the draw. The texture therefore borrows this upload.
    pub fn bind_in_place<'d>(&'d self, device: &'d Device) -> Result<NativeTexture<'d>, String> {
        graphics_ring(device)?;
        const PAGE: usize = 4096;
        const IN_PLACE_BYTES: usize = 1 << 20;
        if let Cow::Borrowed(bytes) = self.bytes
            && bytes.len() >= IN_PLACE_BYTES
            && bytes.len().is_multiple_of(PAGE)
            && bytes.as_ptr().addr().is_multiple_of(PAGE)
            && std::env::var_os("NEO_RENDERER_COPY_TARGETS").is_none()
            // The GPU only reads these pages, and the caller keeps them unchanged while this
            // upload is borrowed. Memory the driver cannot pin falls back to a copy.
            && let Ok(buffer) =
                unsafe { device.wrap_user_anywhere(bytes.as_ptr().cast_mut(), bytes.len() as u64) }
            && let Ok(descriptor) = self.descriptor_at(buffer.va, buffer.size)
        {
            return Ok(NativeTexture { buffer, descriptor });
        }
        self.bind(device)
    }
}

fn source_layout(
    guest: TSharp,
    format: &Format,
    guest_base: u64,
    [width, height]: [u32; 2],
) -> Result<Layout, String> {
    if width != guest.width() || height != guest.height() {
        return Err(format!(
            "sampled guest extent {}x{} differs from producer {}x{}",
            guest.width(),
            guest.height(),
            width,
            height
        ));
    }
    let surface = guest.surface(format, guest.max_mip() + 1, 1)?;
    let layout = Layout::new(&surface)?;
    let actual_base = guest.base_field() & !(u64::from(surface.pipe_bank_xor) << 8);
    if guest_base != actual_base
        || actual_base == 0
        || !actual_base.is_multiple_of(u64::from(layout.base_align))
        || actual_base
            .checked_add(layout.total_size)
            .is_none_or(|end| end > ADDRESS_LIMIT)
    {
        return Err(format!(
            "sampled guest T# base {actual_base:#x} does not identify producer {guest_base:#x}",
        ));
    }
    Ok(layout)
}

fn world_scene_plane_layout(guest: TSharp, guest_base: u64, extent: [u32; 2]) -> Result<Layout, String> {
    let mut controls: [u32; 7] = guest.0[1..].try_into().unwrap();
    controls[0] &= !0xff;
    if !matches!(
        controls,
        [0xca90_0000, 0x0147_c11f, 0x9050_0fac, 0, 0x0070_0000, 0, 0]
            | [0xc010_0000, 0x003f_c03f, 0x9058_0204, 0, 0x0070_0080, 0, 0]
            | [0xc070_0000, 0x01b4_c17f, 0x9050_0204, 0, 0x0070_0000, 0, 0]
    ) {
        return Err("world scene image differs from its checked descriptor".into());
    }
    let format = tile::format(guest.format()).ok_or("world scene image format is missing")?;
    // The R8 plane's mip zero follows the smaller levels in its tiled backing.
    source_layout(guest, format, guest_base, extent)
}

/// A checked world material array with one resident mip tail per layer.
pub(crate) struct WorldSparseTailArray {
    guest: TSharp,
    layout: Layout,
}

impl WorldSparseTailArray {
    const TAIL_BYTES: u64 = 0x10000;

    pub(crate) fn a93a(guest: TSharp, guest_base: u64) -> Result<Self, String> {
        let (slices, slice_bytes) = match Self::controls(guest) {
            [0xca90_0000, 0x007f_c07f, 0xd097_1fac, 1, 0x0070_0070, 0, 0] => (2, 0x30000),
            [0xc380_0000, 0x003f_c03f, 0xd096_2fac, 1, 0x0070_0060, 0, 0] => (2, 0x60000),
            [0xcb10_0000, 0x007f_c07f, 0xd097_222c, 2, 0x0070_0070, 0, 0] => (3, 0x60000),
            _ => return Err("PSA93A sparse array differs from its checked descriptor".into()),
        };
        Self::checked(guest, guest_base, slices, slice_bytes)
    }

    pub(crate) fn ps112b(guest: TSharp, guest_base: u64) -> Result<Self, String> {
        if Self::controls(guest) != [0xcb10_0000, 0x007f_c07f, 0xd097_222c, 1, 0x0070_0070, 0, 0] {
            return Err("PS112B sparse array differs from its checked descriptor".into());
        }
        Self::checked(guest, guest_base, 2, 0x60000)
    }

    fn controls(guest: TSharp) -> [u32; 7] {
        let mut controls: [u32; 7] = guest.0[1..].try_into().unwrap();
        controls[0] &= !0xff;
        controls
    }

    fn checked(guest: TSharp, guest_base: u64, slices: u32, slice_bytes: u64) -> Result<Self, String> {
        let format = tile::format(guest.format()).ok_or("world sparse array format is missing")?;
        let layout = source_layout(guest, format, guest_base, [guest.width(), guest.height()])?;
        let first = guest.base_level() as usize;
        let (excluded, sampled) = layout.mips.split_at(first);
        if layout.slices != slices
            || layout.slice_size != slice_bytes
            || layout.total_size != slice_bytes * u64::from(slices)
            || u64::from(layout.base_align) != Self::TAIL_BYTES
            || layout.first_tail_level as usize != first
            || guest.last_level() as usize + 1 != layout.mips.len()
            || sampled
                .iter()
                .any(|mip| !mip.in_tail || mip.offset != 0 || mip.size != Self::TAIL_BYTES)
            || excluded.iter().any(|mip| mip.offset < Self::TAIL_BYTES)
        {
            return Err(
                "world sparse array differs from its checked layer and mip tail layout".into(),
            );
        }
        Ok(Self { guest, layout })
    }

    /// Original guest ranges to read independently, in physical array layer order.
    pub(crate) fn capture_ranges(
        &self,
    ) -> impl ExactSizeIterator<Item = std::ops::Range<u64>> + '_ {
        (0..self.layout.slices).map(|layer| {
            let base = self.guest.base_field() + u64::from(layer) * self.layout.slice_size;
            base..base + Self::TAIL_BYTES
        })
    }

    /// The input consists of the complete captured tails in `capture_ranges` order.
    /// Excluded mips reserve space in the native BO to preserve the descriptor's layer stride.
    pub(crate) fn upload(&self, packed_tails: &[u8]) -> Result<TextureUpload<'static>, String> {
        let tail_bytes = Self::TAIL_BYTES as usize;
        if packed_tails.len() != self.layout.slices as usize * tail_bytes {
            return Err("world sparse array needs one complete captured tail per layer".into());
        }
        let mut native = vec![0; self.layout.total_size as usize];
        for (layer, tail) in native
            .chunks_exact_mut(self.layout.slice_size as usize)
            .zip(packed_tails.chunks_exact(tail_bytes))
        {
            layer[..tail_bytes].copy_from_slice(tail);
        }
        Ok(TextureUpload {
            descriptor: self.guest,
            bytes: Cow::Owned(native),
            row_pitch: self.layout.mips[0].pitch * self.layout.surface.bytes,
            native_mode: self.layout.surface.mode,
            base_alignment: self.layout.base_align,
        })
    }
}

fn standard_array_layout(
    guest: TSharp,
    guest_base: u64,
    extent: [u32; 2],
) -> Result<Layout, String> {
    let controls = [
        guest.0[1] & !0xff,
        guest.0[2] & !RESOURCE_LEVEL,
        guest.0[3],
        guest.0[4],
        guest.0[5],
        guest.0[6],
        guest.0[7],
    ];
    let (slices, slice_bytes, total_bytes) = match (guest.format(), controls) {
        // BC7 512x512, mips 0..9, 32 layers in mode S_64KB.
        (BC7_UNORM, [0xcb50_0000, 0x007f_c07f, 0xd099_0fac, 31, 0x0070_0090, 0, 0]) => {
            (32, 0x60000, 0xc00000)
        }
        // R16_UNORM 64x64, mip 0, 32 layers in mode S_4KB.
        (R16_UNORM, [0xc070_0000, 0x000f_c00f, 0xd050_0204, 31, 0x0070_0000, 0, 0]) => {
            (32, 0x2000, 0x40000)
        }
        // PSA93A's six one-texel fallback layers.
        (RGBA8_UNORM, [0x0380_0000, 0, 0xd050_0fac, 5, 0x0070_0000, 0, 0]) => {
            (6, 0x1000, 0x6000)
        }
        (BC5_UNORM, [0xcb10_0000, 0x003f_c03f, 0xd098_022c, 47, 0x0070_0080, 0, 0])
        | (BC7_UNORM, [0xcb50_0000, 0x003f_c03f, 0xd098_0fac, 47, 0x0070_0080, 0, 0]) => {
            (48, 0x20000, 0x600000)
        }
        (BC1_UNORM, [0xca90_0000, 0x007f_c07f, 0xd057_0fac, 0, 0x0070_0070, 0, 0]) => {
            (1, 0x2b000, 0x2b000)
        }
        (RGBA8_UNORM, [0xc380_0000, 0x001f_c01f, 0xd055_0fac, 0, 0x0070_0050, 0, 0]) => {
            (1, 0x16000, 0x16000)
        }
        (RGBA8_UNORM, [0xc380_0000, 0x003f_c03f, 0xd056_0fac, 0, 0x0070_0060, 0, 0]) => {
            (1, 0x56000, 0x56000)
        }
        (BC5_UNORM, [0xcb10_0000, 0x007f_c07f, 0xd097_022c, 1, 0x0070_0070, 0, 0]) => {
            (2, 0x60000, 0xc0000)
        }
        _ => return Err("sampled array differs from a checked standard-tiled layout".into()),
    };
    let format = tile::format(guest.format()).ok_or("standard array format is missing")?;
    let layout = source_layout(guest, format, guest_base, extent)?;
    if layout.slices != slices
        || layout.slice_size != slice_bytes
        || layout.total_size != total_bytes
    {
        return Err("sampled array backing differs from its checked slice layout".into());
    }
    Ok(layout)
}

fn rgba8_layouts(
    guest: TSharp,
    guest_base: u64,
    extent: [u32; 2],
) -> Result<(Layout, Layout), String> {
    let format = color_format(guest)?;
    let guest_layout = source_layout(guest, format, guest_base, extent)?;
    let native = guest_layout.surface.with_mode(tile::LINEAR);
    let native_layout = Layout::new(&native)?;
    if native_layout.total_size > MAX_TEXTURE_BYTES || guest_layout.total_size > MAX_TEXTURE_BYTES {
        return Err("sampled RGBA8 target exceeds the 64 MiB texture budget".into());
    }
    Ok((guest_layout, native_layout))
}

fn standard_uncompressed_layout(
    guest: TSharp,
    guest_base: u64,
    extent: [u32; 2],
) -> Result<Layout, String> {
    if guest.ty() == TEXTURE_3D {
        let mut controls: [u32; 7] = guest.0[1..].try_into().unwrap();
        controls[0] &= !0xff;
        if controls != [0xc470_0000, 0x0003_c007, 0xa050_0fac, 15, 0x0070_0000, 0, 0] {
            return Err("unsupported standard tiled volume format or descriptor controls".into());
        }
        let format = tile::format(RGBA16_FLOAT).ok_or("standard volume format is missing")?;
        let layout = source_layout(guest, format, guest_base, extent)?;
        if layout.total_size != 0x10000 || layout.base_align != 0x1000 {
            return Err("sampled volume backing differs from its checked tile layout".into());
        }
        return Ok(layout);
    }
    check_2d_view(guest)?;
    let profile = (guest.format(), guest.tile_mode(), guest.dst_sel());
    let supported = matches!(
        profile,
        (R32_FLOAT, tile::S_4KB, R_PLANE_SELECTORS)
            | (RG16_UNORM, tile::S_256B, RG_PLANE_SELECTORS)
    ) || (profile == (RGBA8_SRGB, tile::S_4KB, IDENTITY_SELECTORS)
        && [guest.width(), guest.height()] == [64, 256]);
    if !supported
        || guest.0[1] & !(0xff | 0x1ff << 20 | 3 << 30) != 0
        || guest.0[2] & !(0xfff | 0x3fff << 14 | RESOURCE_LEVEL) != 0
        || guest.0[3] >> 25 & 7 != 0
        || guest.0[4] != 0
        || guest.0[5] & !PERF_MOD_FIELD != 0
        || guest.0[6] != 0
        || guest.0[7] != 0
    {
        return Err("unsupported standard tiled 2D plane format or descriptor controls".into());
    }
    let format = tile::format(guest.format()).ok_or("standard plane format is missing")?;
    let layout = source_layout(guest, format, guest_base, extent)?;
    if layout.total_size > MAX_TEXTURE_BYTES {
        return Err("standard tiled plane exceeds the 64 MiB texture budget".into());
    }
    Ok(layout)
}

fn bc7_layout(guest: TSharp, guest_base: u64, extent: [u32; 2]) -> Result<(Layout, u64), String> {
    if !matches!(guest.format(), BC7_UNORM | BC7_SRGB) {
        return Err("BC7 upload requires a BC7 format".into());
    }
    block_compressed_layout(guest, guest_base, extent)
}

fn measured_bc1_tail(extent: [u32; 2], levels: [u32; 3]) -> bool {
    matches!(
        (extent, levels),
        ([1024, 1024], [3, 8, 8])
            | ([1024, 512], [3, 7, 7])
            | ([512, 512], [3, 7, 7])
            | ([256, 256], [1, 6, 6])
    )
}

fn block_compressed_layout(
    guest: TSharp,
    guest_base: u64,
    extent: [u32; 2],
) -> Result<(Layout, u64), String> {
    checked_block_layout(guest, guest_base, extent, false)
}

fn world_bc1_layout(
    guest: TSharp,
    guest_base: u64,
    extent: [u32; 2],
) -> Result<(Layout, u64), String> {
    let max_side = if world_bc1_standard_64kb(guest) { 4096 } else { 2048 };
    if !matches!(guest.format(), BC1_UNORM | BC1_SRGB)
        || !extent
            .into_iter()
            .all(|side| (4..=max_side).contains(&side) && side.is_power_of_two())
    {
        return Err(
            "world material BC1 dimensions or format differ from the bounded layout".into(),
        );
    }
    checked_block_layout(guest, guest_base, extent, true)
}

fn world_bc1_standard_64kb(guest: TSharp) -> bool {
    guest.tile_mode() == tile::S_64KB
        && (guest.format() == BC1_UNORM
            || (guest.format() == BC1_SRGB
                && matches!(
                    (
                        [guest.width(), guest.height()],
                        [guest.base_level(), guest.last_level(), guest.max_mip()],
                    ),
                    ([2048, 2048], [0 | 1, 9, 9]) | ([1024, 2048], [2 | 3, 8, 8])
                )))
}

fn checked_block_layout(
    guest: TSharp,
    guest_base: u64,
    extent: [u32; 2],
    world_bc1: bool,
) -> Result<(Layout, u64), String> {
    let supported = match guest.format() {
        BC1_UNORM | BC1_SRGB => {
            let extent = [guest.width(), guest.height()];
            let levels = [guest.base_level(), guest.last_level(), guest.max_mip()];
            let shape = (guest.format(), extent, levels);
            let legacy = shape == (BC1_UNORM, [1024, 1024], [2, 8, 8]);
            let standard = world_bc1
                || matches!(
                    shape,
                    (_, [1024, 1024], [1, 8, 8])
                        | (_, [512, 512], [1, 7, 7])
                        | (_, [512, 256], [1, 6, 6])
                        | (_, [512, 128], [1, 5, 5])
                        | (_, [512, 64], [1, 4, 4])
                        | (_, [64, 1024], [0 | 3, 4, 4])
                        | (_, [256, 64], [0, 4, 4])
                        | (BC1_SRGB, [128, 64], [0, 4, 4])
                        | (BC1_SRGB, [256, 128], [1, 5, 5])
                        | (_, [128, 128], [0, 5, 5])
                        | (BC1_UNORM, [4, 4], [0, 0, 0])
                        | (BC1_SRGB, [256, 256], [0, 6, 6])
                )
                || measured_bc1_tail(extent, levels);
            let controls = guest.0[1] & !(0xff | 0x1ff << 20 | 3 << 30) == 0
                && guest.0[2] & !(0xfff | 0x3fff << 14 | RESOURCE_LEVEL) == 0
                && guest.0[5] & CORNER_SAMPLES == 0;
            let standard_64kb = world_bc1 && world_bc1_standard_64kb(guest) && controls;
            guest.dst_sel() == IDENTITY_SELECTORS
                && (standard_64kb
                    || (guest.tile_mode() == tile::S_4KB
                        && ((legacy && !world_bc1) || (standard && controls))))
        }
        BC3_UNORM => {
            guest.tile_mode() == tile::S_4KB
                && [guest.width(), guest.height()] == [32, 32]
                && [guest.base_level(), guest.last_level(), guest.max_mip()] == [0, 3, 3]
                && guest.dst_sel() == IDENTITY_SELECTORS
        }
        BC7_UNORM | BC7_SRGB => {
            matches!(guest.tile_mode(), tile::S_4KB | tile::S_64KB)
                && guest.dst_sel() == IDENTITY_SELECTORS
        }
        BC3_SRGB => {
            guest.dst_sel() == IDENTITY_SELECTORS
                && match (guest.tile_mode(), [guest.width(), guest.height()]) {
                    (tile::S_4KB, [4, 4]) => {
                        [guest.base_level(), guest.last_level(), guest.max_mip()] == [0; 3]
                    }
                    (tile::S_64KB, [1024, 1024]) => {
                        guest.base_level() <= 3 && [guest.last_level(), guest.max_mip()] == [8, 8]
                    }
                    (tile::S_4KB, [512, 512]) => {
                        matches!(guest.base_level(), 1 | 2 | 3)
                            && [guest.last_level(), guest.max_mip()] == [7, 7]
                    }
                    _ => false,
                }
        }
        BC4_UNORM => {
            guest.tile_mode() == tile::S_4KB
                && matches!(
                    (
                        [guest.width(), guest.height()],
                        [guest.base_level(), guest.last_level(), guest.max_mip()]
                    ),
                    ([8, 4], [0, 0, 0])
                        | ([4, 4], [0, 2, 2])
                        | ([256, 256], [0 | 1, 6, 6])
                        | ([1024, 1024], [0, 8, 8])
                )
                && guest.dst_sel() == R_PLANE_SELECTORS
        }
        BC5_UNORM => {
            guest.dst_sel() == 0x22c
                && match (guest.tile_mode(), [guest.width(), guest.height()]) {
                    (tile::S_4KB, [4, 4]) => {
                        [guest.base_level(), guest.last_level(), guest.max_mip()] == [0; 3]
                    }
                    (tile::S_4KB, [1024, 1024]) => {
                        [guest.base_level(), guest.last_level(), guest.max_mip()] == [0, 8, 8]
                    }
                    (tile::S_4KB, [256, 256]) => {
                        matches!(guest.base_level(), 0 | 1)
                            && [guest.last_level(), guest.max_mip()] == [6, 6]
                    }
                    (tile::S_4KB, [512, 512]) => {
                        matches!(guest.base_level(), 1 | 3)
                            && [guest.last_level(), guest.max_mip()] == [7, 7]
                    }
                    (tile::S_4KB, [256, 512] | [512, 256]) => {
                        [guest.base_level(), guest.last_level(), guest.max_mip()] == [3, 6, 6]
                    }
                    (tile::S_4KB, [512, 1024]) => {
                        [guest.base_level(), guest.last_level(), guest.max_mip()] == [3, 7, 7]
                    }
                    (tile::S_64KB, [1024, 1024]) => {
                        matches!(guest.base_level(), 2 | 3)
                            && [guest.last_level(), guest.max_mip()] == [8, 8]
                    }
                    _ => false,
                }
        }
        _ => false,
    };
    if !supported
        || guest.ty() != TEXTURE_2D
        || guest.0[3] >> 25 & 7 != 0
        || guest.0[4] != 0
        || guest.0[5] & !(MAX_MIP_FIELD | PERF_MOD_FIELD | CORNER_SAMPLES) != 0
    {
        return Err("block-compressed upload requires a non-array 2D standard-tiled view".into());
    }
    if guest.base_level() > guest.last_level()
        || guest.last_level() > guest.max_mip()
        || guest.max_mip() > guest.width().max(guest.height()).ilog2()
    {
        return Err(
            "block-compressed upload requires a mip view contained in the physical chain".into(),
        );
    }
    if guest.0[6] != 0 || guest.0[7] != 0 {
        return Err("block-compressed upload requires storage with no DCC metadata".into());
    }
    let format = tile::format(guest.format())
        .ok_or("block-compressed format is missing from the tile table")?;
    let layout = source_layout(guest, format, guest_base, extent)?;
    if layout.total_size > MAX_TEXTURE_BYTES {
        return Err("sampled block-compressed mip chain exceeds the 64 MiB texture budget".into());
    }
    // Standard-tiled mip chains place the smaller mips first. A mip in the tail
    // shares the first entire tile. The most detailed visible mip ends the prefix.
    let mip = &layout.mips[guest.base_level() as usize];
    let capture_bytes = mip.offset + mip.size;
    Ok((layout, capture_bytes))
}

fn check_2d_view(guest: TSharp) -> Result<(), String> {
    if guest.ty() != TEXTURE_2D
        || guest.base_level() != 0
        || guest.last_level() != 0
        || guest.max_mip() != 0
        || guest.base_array() != 0
        || guest.0[5] & 0xf != 0
    {
        return Err("sampled target must describe one non-array 2D mip at level zero".into());
    }
    Ok(())
}

fn color_format(guest: TSharp) -> Result<&'static Format, String> {
    check_2d_view(guest)?;
    if !matches!(guest.format(), RGBA8_UNORM | RGBA8_SRGB) {
        return Err(format!(
            "unsupported sampled RGBA8 format {}",
            guest.format()
        ));
    }
    let channels = guest.dst_sel();
    if (0..4).any(|channel| matches!(channels >> (channel * 3) & 7, 2 | 3))
        || guest.0[3] >> 25 & 7 > 5
    {
        return Err("sampled target uses a reserved component or border-color swizzle".into());
    }
    if guest.tile_mode() == tile::Z_X_64KB {
        return Err("sampled RGBA8 target uses a depth tile mode".into());
    }
    tile::format(guest.format()).ok_or("RGBA8 format is missing from the tile table".into())
}

fn pack_rows(
    source: &[u8],
    width: u32,
    height: u32,
    row_pitch: u32,
) -> Result<Cow<'_, [u8]>, String> {
    let packed_pitch = width as usize * RGBA_BYTES;
    let row_pitch = row_pitch as usize;
    if source.len() != packed_pitch * height as usize {
        return Err("resolved RGBA8 byte count does not match the producer's extent".into());
    }
    if packed_pitch == row_pitch {
        return Ok(Cow::Borrowed(source));
    }
    let mut bytes = vec![0; row_pitch * height as usize];
    for (src, dst) in source
        .chunks_exact(packed_pitch)
        .zip(bytes.chunks_exact_mut(row_pitch))
    {
        dst[..packed_pitch].copy_from_slice(src);
    }
    Ok(Cow::Owned(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUEST: u64 = 0x1023_0000;
    const HOST: u64 = 0x1234_5678_ab00;
    const XYZW: u32 = 0xfac;
    const ZYXW: u32 = 0xf2e;

    fn descriptor(width: u32, height: u32, mode: u32, format: u32, selectors: u32) -> [u32; 8] {
        let width = width - 1;
        [
            (GUEST >> 8) as u32,
            (GUEST >> 40) as u32 | format << 20 | (width & 3) << 30,
            width >> 2 | (height - 1) << 14,
            selectors | mode << 20 | TEXTURE_2D << 28,
            0,
            0,
            0,
            0,
        ]
    }

    fn bc7_descriptor(width: u32, height: u32, last_level: u32) -> [u32; 8] {
        let mut raw = descriptor(width, height, tile::S_4KB, BC7_UNORM, IDENTITY_SELECTORS);
        raw[3] |= last_level << 16;
        raw[5] = PERF_MOD_FIELD | last_level << 4;
        raw
    }

    #[test]
    fn standard_arrays_keep_original_layers_mips_and_physical_bytes() {
        let host = 0x1234_5678_0000;
        for (raw, extent, slice_bytes, pitch, alignment) in [
            (
                [
                    0x0403_0000,
                    0xcb50_0008,
                    0x007f_c07f,
                    0xd099_0fac,
                    31,
                    0x0070_0090,
                    0,
                    0,
                ],
                [512, 512],
                0x60000,
                2048,
                0x10000,
            ),
            (
                [
                    0x0611_b2b0,
                    0xc070_0008,
                    0x000f_c00f,
                    0xd050_0204,
                    31,
                    0x0070_0000,
                    0,
                    0,
                ],
                [64, 64],
                0x2000,
                128,
                0x1000,
            ),
        ] {
            let base = TSharp(raw).base_field();
            let bytes = 32 * slice_bytes;
            let layout = standard_array_layout(TSharp(raw), base, extent).unwrap();
            assert_eq!(layout.slice_size, slice_bytes);
            assert_eq!(layout.base_align, alignment);
            assert_eq!(
                layout.offset(0, 0, 0, 31),
                31 * slice_bytes + layout.mips[0].offset
            );
            assert_eq!(
                TextureUpload::standard_array_capture_bytes(raw, base, extent).unwrap(),
                bytes,
            );
            let mut backing = vec![0; bytes as usize];
            for (layer, slice) in backing.chunks_exact_mut(slice_bytes as usize).enumerate() {
                slice.fill(layer as u8);
            }
            let source = |data| TargetSource {
                guest_base: base,
                width: extent[0],
                height: extent[1],
                pixels: PixelSource::GuestTiled(data),
            };
            let upload = TextureUpload::new_standard_array(raw, source(&backing)).unwrap();
            assert!(std::ptr::eq(upload.bytes(), backing.as_slice()));
            assert_eq!(upload.row_pitch(), pitch);
            let mut expected = raw;
            expected[0] = (host >> 8) as u32;
            expected[1] = (raw[1] & !0xff) | (host >> 40) as u32;
            expected[2] |= RESOURCE_LEVEL;
            expected[5] = (raw[5] & MAX_MIP_FIELD) | 4 << 20;
            assert_eq!(upload.descriptor_at(host, bytes).unwrap(), expected);
            assert!(upload.descriptor_at(host + 256, bytes).is_err());
            assert!(upload.descriptor_at(host, bytes - 1).is_err());
            assert!(
                TextureUpload::new_standard_array(raw, source(&backing[..backing.len() - 1]))
                    .is_err()
            );
            assert!(TextureUpload::block_compressed_capture_bytes(raw, base, extent).is_err());
            let mut bad_layer = raw;
            bad_layer[4] = (1 << 16) | 31;
            assert!(TextureUpload::standard_array_capture_bytes(bad_layer, base, extent).is_err());
            assert!(TextureUpload::standard_array_capture_bytes(raw, base + 256, extent).is_err());
        }
    }

    #[test]
    fn standard_tiled_planes_preserve_exact_storage_and_sampler_controls() {
        let cases = [
            (
                [0x1059d060, 0x01600000, 0, 0x90500204, 0, 0x00700000, 0, 0],
                4096,
                128,
            ),
            (
                [
                    0x10e05620, 0xc1700000, 0x001fc01f, 0x9010022c, 0, 0x00700000, 0, 0,
                ],
                65536,
                512,
            ),
        ];
        for (raw, bytes, pitch) in cases {
            let guest = TSharp(raw);
            let base = guest.base_field();
            let extent = [guest.width(), guest.height()];
            let [width, height] = extent;
            let storage: Vec<_> = (0..bytes).map(|i| (i ^ (i >> 8)) as u8).collect();
            let source = |pixels| TargetSource {
                guest_base: base,
                width,
                height,
                pixels: PixelSource::GuestTiled(pixels),
            };
            assert_eq!(
                TextureUpload::standard_uncompressed_capture_bytes(raw, base, extent).unwrap(),
                bytes as u64
            );
            let upload = TextureUpload::new_standard_uncompressed(raw, source(&storage)).unwrap();
            assert_eq!(upload.row_pitch(), pitch);
            assert_eq!(upload.bytes(), storage);
            let host = 0x1234_5678_0000;
            let rebound = upload.descriptor_at(host, bytes as u64).unwrap();
            let mut expected = guest.retargeted(host, guest.tile_mode()).0;
            expected[2] |= RESOURCE_LEVEL;
            expected[5] = 4 << 20;
            assert_eq!(rebound, expected);
            assert!(upload.descriptor_at(host + 1, bytes as u64).is_err());
            assert!(upload.descriptor_at(host, bytes as u64 - 1).is_err());
            assert!(TextureUpload::new_standard_uncompressed(raw, source(&storage[1..])).is_err());
            assert!(
                TextureUpload::new_standard_uncompressed(
                    raw,
                    TargetSource {
                        pixels: PixelSource::ResolvedRgba8(&storage),
                        ..source(&storage)
                    },
                )
                .is_err()
            );
            assert!(
                TextureUpload::standard_uncompressed_capture_bytes(raw, base + 0x100, extent)
                    .is_err()
            );
            for (word, bit) in [
                (1, 8),  // Minimum LOD.
                (1, 29), // Reserved control.
                (2, 12), // Auxiliary image control.
                (3, 1),  // Reserved component selector.
                (3, 12), // Base mip.
                (3, 16), // Last mip.
                (3, 20), // Unverified swizzle mode.
                (3, 25), // Border color swizzle.
                (4, 1),  // Nonzero array, depth or pitch control.
                (5, 4),  // Maximum mip.
                (5, 23), // Corner sample mode.
                (6, 21), // Compression.
                (7, 1),  // Metadata address.
            ] {
                let mut invalid = raw;
                invalid[word] ^= 1 << bit;
                assert!(
                    TextureUpload::new_standard_uncompressed(invalid, source(&storage)).is_err()
                );
            }
        }
    }

    #[test]
    fn active_mrt_bc5_bc7_s4kb_views_cover_their_exact_visible_prefix() {
        let cases = [
            [
                0x05728320, 0xcb500008, 0x007fc07f, 0x90573fac, 0, 0x00700070, 0, 0,
            ],
            [
                0x05728340, 0xcb100008, 0x007fc07f, 0x9057322c, 0, 0x00700070, 0, 0,
            ],
        ];
        for raw in cases {
            let guest = TSharp(raw);
            let guest_base = guest.base_field();
            let data = [0x87; 0x2000];
            let source = |bytes| TargetSource {
                guest_base,
                width: 512,
                height: 512,
                pixels: PixelSource::GuestTiled(bytes),
            };
            assert_eq!(
                TextureUpload::block_compressed_capture_bytes(raw, guest_base, [512; 2]).unwrap(),
                0x2000
            );
            let upload = TextureUpload::new_block_compressed(raw, source(&data)).unwrap();
            assert_eq!(upload.bytes().len(), 352256);
            assert_eq!(&upload.bytes()[..data.len()], &data);
            assert!(upload.bytes()[data.len()..].iter().all(|&byte| byte == 0));
            let host = HOST & !4095;
            let native = TSharp(upload.descriptor_at(host, 352256).unwrap());
            assert_eq!(
                [
                    native.format(),
                    native.tile_mode(),
                    native.base_level(),
                    native.last_level(),
                    native.dst_sel()
                ],
                [guest.format(), 5, 3, 7, guest.dst_sel()]
            );
            assert!(TextureUpload::new_block_compressed(raw, source(&data[..4096])).is_err());
        }
    }

    #[test]
    fn measured_bc1_world_views_preserve_every_resident_mip() {
        const PREFIX: usize = 0x2b000;
        const ALLOCATION: usize = 0xab000;
        let cases = [
            [
                0x00320050, 0xcaa00008, 0x00ffc0ff, 0x90581fac, 0, 0x00700080, 0, 0,
            ],
            [
                0x00323050, 0xca900008, 0x00ffc0ff, 0x90581fac, 0, 0x00700080, 0, 0,
            ],
            [
                0x00366050, 0xca900008, 0x00ffc0ff, 0x90581fac, 0, 0x00700080, 0, 0,
            ],
        ];
        let layout_ranges = [
            (0xb000, 0x20000),
            (0x3000, 0x8000),
            (0x1000, 0x2000),
            (0, 0x1000),
            (0, 0x1000),
            (0, 0x1000),
            (0, 0x1000),
            (0, 0x1000),
        ];
        let data: Vec<_> = (0..PREFIX).map(|i| (i ^ (i >> 12)) as u8).collect();
        for raw in cases {
            let guest = TSharp(raw);
            let guest_base = guest.base_field();
            let source = |pixels| TargetSource {
                guest_base,
                width: 1024,
                height: 1024,
                pixels: PixelSource::GuestTiled(pixels),
            };
            let (layout, prefix) = block_compressed_layout(guest, guest_base, [1024; 2]).unwrap();
            assert_eq!(prefix, PREFIX as u64);
            assert_eq!(layout.total_size, ALLOCATION as u64);
            assert_eq!(layout.mips[0].offset, prefix);
            for (mip, (offset, bytes)) in layout.mips[1..].iter().zip(layout_ranges) {
                assert_eq!((mip.offset, mip.size), (offset, bytes));
                assert!(offset + bytes <= prefix);
            }
            let upload = TextureUpload::new_block_compressed(raw, source(&data)).unwrap();
            assert_eq!(upload.bytes().len(), ALLOCATION);
            assert_eq!(&upload.bytes()[..PREFIX], &data);
            assert!(upload.bytes()[PREFIX..].iter().all(|&byte| byte == 0));
            let host = HOST & !4095;
            let native = TSharp(upload.descriptor_at(host, ALLOCATION as u64).unwrap());
            assert_eq!(native.base_field(), host);
            assert_eq!(native.format(), guest.format());
            assert_eq!(native.0[3], guest.0[3]);
            assert_eq!(native.max_mip(), 8);
            assert!(upload.descriptor_at(host, PREFIX as u64).is_err());
            assert!(TextureUpload::new_block_compressed(raw, source(&[])).is_err());
            assert!(TextureUpload::new_block_compressed(raw, source(&data[..PREFIX - 1])).is_err());
            for (word, bit) in [
                (1, 8),  // Minimum LOD.
                (1, 29), // Unsupported resource control.
                (2, 12), // Auxiliary image control.
                (3, 0),  // Component selector.
                (3, 12), // Base mip zero would need missing data.
                (3, 16), // Last mip.
                (3, 20), // Swizzle.
                (3, 25), // Border color swizzle.
                (4, 5),  // Array, depth or pitch control.
                (5, 4),  // Maximum mip.
                (5, 23), // Corner sample mode.
                (6, 21), // Compression.
                (7, 0),  // Metadata address.
            ] {
                let mut invalid = raw;
                invalid[word] ^= 1 << bit;
                assert!(
                    TextureUpload::block_compressed_capture_bytes(invalid, guest_base, [1024; 2])
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn ordered_world_bc1_views_preserve_complete_mip_zero_storage() {
        let cases = [
            (
                [
                    0x040a3f60, 0xca900008, 0x0000c000, 0x90500fac, 0, 0x00700000, 0, 0,
                ],
                0x1000,
            ),
            (
                [
                    0x0458a820, 0xca900008, 0x0000c000, 0x90500fac, 0, 0x00700000, 0, 0,
                ],
                0x1000,
            ),
            (
                [
                    0x05ad3240, 0xcaa00008, 0x003fc03f, 0x90560fac, 0, 0x00700060, 0, 0,
                ],
                0xb000,
            ),
        ];
        for (raw, size) in cases {
            let guest = TSharp(raw);
            let base = guest.base_field();
            let extent = [guest.width(), guest.height()];
            let data: Vec<_> = (0..size).map(|i| (i ^ (i >> 8)) as u8).collect();
            let source = |bytes| TargetSource {
                guest_base: base,
                width: extent[0],
                height: extent[1],
                pixels: PixelSource::GuestTiled(bytes),
            };
            assert_eq!(
                TextureUpload::block_compressed_capture_bytes(raw, base, extent).unwrap(),
                size as u64,
            );
            let upload = TextureUpload::new_block_compressed(raw, source(&data)).unwrap();
            assert_eq!(upload.bytes(), data);
            let native = TSharp(upload.descriptor_at(HOST & !4095, size as u64).unwrap());
            assert_eq!(native.format(), guest.format());
            assert_eq!(native.0[3], guest.0[3]);
            assert_eq!(native.max_mip(), guest.max_mip());
            assert!(TextureUpload::new_block_compressed(raw, source(&data[1..])).is_err());
            let mut incompatible = raw;
            let other_format = if guest.format() == BC1_UNORM {
                BC1_SRGB
            } else {
                BC1_UNORM
            };
            incompatible[1] = (incompatible[1] & !(0x1ff << 20)) | other_format << 20;
            assert!(
                TextureUpload::block_compressed_capture_bytes(incompatible, base, extent).is_err()
            );
        }
    }

    #[test]
    fn rectangular_world_bc1_keeps_the_sampled_mips_and_complete_storage() {
        const PREFIX: usize = 0x6000;
        const FULL: usize = 0x16000;
        let data: Vec<_> = (0..FULL).map(|i| (i ^ (i >> 12)) as u8).collect();
        for format in [BC1_UNORM, BC1_SRGB] {
            let raw = [
                0x005f_2b80,
                0xc000_0008 | format << 20,
                0x003f_c07f,
                0x9056_1fac,
                0,
                0x0070_0060,
                0,
                0,
            ];
            let guest = TSharp(raw);
            let base = guest.base_field();
            let extent = [512, 256];
            let source = |pixels| TargetSource {
                guest_base: base,
                width: extent[0],
                height: extent[1],
                pixels: PixelSource::GuestTiled(pixels),
            };
            let (layout, prefix) = block_compressed_layout(guest, base, extent).unwrap();
            assert_eq!((layout.total_size, prefix), (FULL as u64, PREFIX as u64));
            assert_eq!(layout.mips[0].offset, prefix);
            for mip in &layout.mips[1..=6] {
                assert!(mip.offset + mip.size <= prefix);
            }
            let full = TextureUpload::new_block_compressed(raw, source(&data)).unwrap();
            let active = TextureUpload::new_block_compressed(raw, source(&data[..PREFIX])).unwrap();
            assert_eq!(full.bytes(), data);
            assert_eq!(&active.bytes()[..PREFIX], &data[..PREFIX]);
            assert!(active.bytes()[PREFIX..].iter().all(|&byte| byte == 0));
            let native = TSharp(active.descriptor_at(HOST & !4095, FULL as u64).unwrap());
            assert_eq!(native.0[3], guest.0[3]);
            assert_eq!(native.format(), format);
            assert_eq!(native.max_mip(), 6);
            assert!(TextureUpload::new_block_compressed(raw, source(&data[..PREFIX - 1])).is_err());
            let mut base_zero = raw;
            base_zero[3] &= !(0xf << 12);
            assert!(block_compressed_layout(TSharp(base_zero), base, extent).is_err());
        }
    }

    #[test]
    fn square_world_bc1_view_uses_all_sampled_mips_before_the_unmapped_base() {
        const PREFIX: usize = 0xb000;
        const FULL: usize = 0x2b000;
        let data: Vec<_> = (0..FULL).map(|i| (i ^ (i >> 12)) as u8).collect();
        for (format, base_word) in [(BC1_SRGB, 0x0032_34c0), (BC1_UNORM, 0x0032_3640)] {
            let raw = [
                base_word,
                0xc000_0008 | format << 20,
                0x007f_c07f,
                0x9057_1fac,
                0,
                0x0070_0070,
                0,
                0,
            ];
            let guest = TSharp(raw);
            let base = guest.base_field();
            let extent = [512, 512];
            let source = |pixels| TargetSource {
                guest_base: base,
                width: extent[0],
                height: extent[1],
                pixels: PixelSource::GuestTiled(pixels),
            };
            let (layout, prefix) = block_compressed_layout(guest, base, extent).unwrap();
            assert_eq!((layout.total_size, prefix), (FULL as u64, PREFIX as u64));
            assert_eq!(layout.mips[0].offset, prefix);
            for mip in &layout.mips[1..=7] {
                assert!(mip.offset + mip.size <= prefix);
            }
            let upload = TextureUpload::new_block_compressed(raw, source(&data[..PREFIX])).unwrap();
            assert_eq!(&upload.bytes()[..PREFIX], &data[..PREFIX]);
            assert!(upload.bytes()[PREFIX..].iter().all(|&byte| byte == 0));
            let native = TSharp(upload.descriptor_at(HOST & !4095, FULL as u64).unwrap());
            assert_eq!(native.0[3], raw[3]);
            assert_eq!(native.format(), format);
            assert_eq!(native.max_mip(), 7);
            assert!(TextureUpload::new_block_compressed(raw, source(&data[..PREFIX - 1])).is_err());
            let mut incompatible = raw;
            incompatible[3] &= !(0xf << 12);
            assert!(block_compressed_layout(TSharp(incompatible), base, extent).is_err());
            let mut incompatible = raw;
            incompatible[1] |= 1 << 8;
            assert!(block_compressed_layout(TSharp(incompatible), base, extent).is_err());
        }
    }

    #[test]
    fn world_bc1_tail_view_preserves_the_active_mips_and_color_format() {
        for (base_word, w2, w3, w5, extent, active, allocation) in [
            (
                0x0069_12c0,
                0x00ff_c0ff,
                0x9058_3fac,
                0x0070_0080,
                [1024, 1024],
                0x3000,
                0xab000,
            ),
            (
                0x0069_0c80,
                0x007f_c0ff,
                0x9057_3fac,
                0x0070_0070,
                [1024, 512],
                0x2000,
                0x56000,
            ),
            (
                0x0059_3da0,
                0x007f_c07f,
                0x9057_3fac,
                0x0070_0070,
                [512, 512],
                0x1000,
                0x2b000,
            ),
            (
                0x0492_9e00,
                0x003f_c03f,
                0x9056_1fac,
                0x0070_0060,
                [256, 256],
                0x3000,
                0xb000,
            ),
            (
                0x006a_f880,
                0x000f_c07f,
                0x9054_1fac,
                0x0070_0040,
                [512, 64],
                0x4000,
                0x8000,
            ),
        ] {
            let full: Vec<_> = (0..allocation).map(|i| (i ^ (i >> 12)) as u8).collect();
            for format in [BC1_UNORM, BC1_SRGB] {
                let raw = [base_word, 0xc000_0008 | (format << 20), w2, w3, 0, w5, 0, 0];
                let guest = TSharp(raw);
                let base = guest.base_field();
                let source = |pixels| TargetSource {
                    guest_base: base,
                    width: extent[0],
                    height: extent[1],
                    pixels: PixelSource::GuestTiled(pixels),
                };
                let (layout, prefix) = block_compressed_layout(guest, base, extent).unwrap();
                assert_eq!(
                    (layout.total_size, prefix),
                    (allocation as u64, active as u64)
                );
                let start = guest.base_level() as usize;
                assert!(layout.mips[..start].iter().all(|mip| mip.offset >= prefix));
                assert!(
                    layout.mips[start..]
                        .iter()
                        .all(|mip| mip.offset + mip.size <= prefix)
                );
                let upload =
                    TextureUpload::new_block_compressed(raw, source(&full[..active])).unwrap();
                assert_eq!(&upload.bytes()[..active], &full[..active]);
                assert!(upload.bytes()[active..].iter().all(|&value| value == 0));
                let native = TSharp(
                    upload
                        .descriptor_at(HOST & !4095, allocation as u64)
                        .unwrap(),
                );
                assert_eq!(native.format(), guest.format());
                assert_eq!(native.0[3], guest.0[3]);
                assert_eq!(native.max_mip(), guest.max_mip());
                assert_eq!(
                    TextureUpload::new_block_compressed(raw, source(&full))
                        .unwrap()
                        .bytes(),
                    full
                );
                assert!(
                    TextureUpload::new_block_compressed(raw, source(&full[..active - 1])).is_err()
                );
                let mut unknown_control = raw;
                unknown_control[5] |= CORNER_SAMPLES;
                assert!(
                    TextureUpload::block_compressed_capture_bytes(unknown_control, base, extent)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn world_bc1_sixty_four_kib_tail_keeps_original_mip_indices() {
        let data = [0xbe; 0x10000];
        for (raw, extent, total) in [
            (
                [
                    0x04e7_0000,
                    0xca90_0008,
                    0x01ff_c1ff,
                    0x9099_3fac,
                    0,
                    0x0070_0090,
                    0,
                    0,
                ],
                [2048, 2048],
                0x2b0000,
            ),
            (
                [
                    0x050a_c000,
                    0xca90_0008,
                    0x01ff_c0ff,
                    0x9098_3fac,
                    0,
                    0x0070_0080,
                    0,
                    0,
                ],
                [1024, 2048],
                0x170000,
            ),
        ] {
            let guest = TSharp(raw);
            let base = guest.base_field();
            let (layout, prefix) = world_bc1_layout(guest, base, extent).unwrap();
            assert_eq!(
                (layout.total_size, layout.first_tail_level, prefix),
                (total, 3, 0x10000)
            );
            assert!(layout.mips[..3].iter().all(|mip| mip.offset >= prefix));
            assert!(
                layout.mips[3..]
                    .iter()
                    .all(|mip| mip.offset == 0 && mip.size == prefix)
            );
            let source = |bytes| TargetSource {
                guest_base: base,
                width: extent[0],
                height: extent[1],
                pixels: PixelSource::GuestTiled(bytes),
            };
            let upload = TextureUpload::new_world_bc1(guest, source(&data)).unwrap();
            assert_eq!(&upload.bytes()[..data.len()], &data);
            let native = TSharp(upload.descriptor_at(HOST & !0xffff, total).unwrap());
            assert_eq!([native.width(), native.height()], extent);
            assert_eq!(native.format(), guest.format());
            assert_eq!(native.0[3], guest.0[3]);
            assert_eq!(native.max_mip(), guest.max_mip());
            assert!(TextureUpload::new_world_bc1(guest, source(&data[..data.len() - 1])).is_err());
            assert!(block_compressed_layout(guest, base, extent).is_err());
            let mut unsupported = guest;
            unsupported.0[3] = (unsupported.0[3] & !(0xf << 12)) | (0xf << 12);
            assert!(world_bc1_layout(unsupported, base, extent).is_err());
        }
    }

    #[test]
    fn world_bc1_4096_view_keeps_native_chain_base_and_mip_offsets() {
        // C94D +0xc5 texture slot at guest VA 0x10042efbc0. Only the descriptor
        // was captured, so exercise the sampled prefix with controlled bytes.
        let guest = TSharp([
            0x04b3_0000,
            0xca90_0008,
            0x03ff_c3ff,
            0x909a_2fac,
            0,
            0x0070_00a0,
            0,
            0,
        ]);
        let base = 0x804_b300_0000;
        let extent = [4096; 2];
        let (layout, prefix) = world_bc1_layout(guest, base, extent).unwrap();
        let mip_ranges = |layout: &Layout| {
            layout
                .mips
                .iter()
                .map(|mip| (mip.offset, mip.size))
                .collect::<Vec<_>>()
        };
        assert_eq!(layout.first_tail_level, 4);
        assert_eq!(
            mip_ranges(&layout),
            [
                (0x2b0000, 0x800000),
                (0xb0000, 0x200000),
                (0x30000, 0x80000),
                (0x10000, 0x20000),
                (0, 0x10000),
                (0, 0x10000),
                (0, 0x10000),
                (0, 0x10000),
                (0, 0x10000),
                (0, 0x10000),
                (0, 0x10000),
            ]
        );
        assert_eq!((layout.total_size, prefix), (0xab0000, 0xb0000));
        assert_eq!(
            TextureUpload::world_bc1_capture_bytes(guest, base, extent),
            Ok(prefix)
        );

        let mut data = vec![0x27; prefix as usize];
        data[0x10000..0x30000].fill(0x79);
        data[0x30000..].fill(0xdd);
        let source = |bytes| TargetSource {
            guest_base: base,
            width: extent[0],
            height: extent[1],
            pixels: PixelSource::GuestTiled(bytes),
        };
        let upload = TextureUpload::new_world_bc1(guest, source(&data)).unwrap();
        assert_eq!(&upload.bytes()[..data.len()], data);
        assert!(upload.bytes()[data.len()..].iter().all(|&byte| byte == 0));

        let host = HOST & !0xffff;
        let native = TSharp(upload.descriptor_at(host, layout.total_size).unwrap());
        assert_eq!(native.base_field(), host);
        assert_eq!([native.width(), native.height()], extent);
        assert_eq!(native.format(), guest.format());
        assert_eq!(native.0[3], guest.0[3]);
        assert_eq!(native.max_mip(), guest.max_mip());
        let format = tile::format(native.format()).unwrap();
        let native_layout = source_layout(native, format, host, extent).unwrap();
        assert_eq!(mip_ranges(&native_layout), mip_ranges(&layout));

        assert!(TextureUpload::new_world_bc1(guest, source(&data[..data.len() - 1])).is_err());
        assert!(upload.descriptor_at(host, prefix).is_err());
        assert!(block_compressed_layout(guest, base, extent).is_err());
        let mut other_level = guest;
        other_level.0[3] = (other_level.0[3] & !(0xf << 12)) | (11 << 12);
        assert!(world_bc1_layout(other_level, base, extent).is_err());
        let mut other_controls = guest;
        other_controls.0[6] = 1 << 21;
        assert!(world_bc1_layout(other_controls, base, extent).is_err());
    }

    #[test]
    fn world_bc1_2048_uses_the_resident_prefix_of_either_active_view() {
        let guest = TSharp([
            0x04f2_0000, 0xca90_0008, 0x01ff_c1ff, 0x9099_2fac, 0, 0x0070_0090, 0, 0,
        ]);
        let extent = [2048; 2];
        let base = guest.base_field();
        let (layout, bytes) = world_bc1_layout(guest, base, extent).unwrap();
        assert_eq!((layout.total_size, bytes), (0x2b0000, 0x30000));
        assert_eq!(
            (layout.mips[2].offset, layout.mips[2].size),
            (0x10000, 0x20000)
        );
        let mut previous_view = guest;
        previous_view.0[3] ^= 1 << 12;
        let (previous_layout, previous_bytes) = world_bc1_layout(previous_view, base, extent).unwrap();
        assert_eq!(previous_layout.total_size, layout.total_size);
        assert_eq!(previous_bytes, 0x10000);

        let mut full_view = guest;
        full_view.0[3] &= !(0xf << 12);
        let pixels = vec![0x93; layout.total_size as usize];
        for format in [BC1_UNORM, BC1_SRGB] {
            full_view.0[1] = (full_view.0[1] & !(0x1ff << 20)) | format << 20;
            let (full_layout, full_bytes) = world_bc1_layout(full_view, base, extent).unwrap();
            assert_eq!(full_bytes, layout.total_size);
            assert_eq!(full_layout.mips[0].offset, 0xb0000);
            let source = |pixels| TargetSource {
                guest_base: base,
                width: extent[0],
                height: extent[1],
                pixels: PixelSource::GuestTiled(pixels),
            };
            let upload = TextureUpload::new_world_bc1(full_view, source(&pixels)).unwrap();
            assert_eq!(upload.bytes(), pixels);
            assert!(TextureUpload::new_world_bc1(full_view, source(&pixels[..pixels.len() - 1])).is_err());
        }
    }

    #[test]
    fn world_bc1_rectangular_64kb_view_preserves_the_mapped_highest_mip() {
        // Exact descriptor from C94D +0xc5, with the guest's 0x30000-byte mapping.
        let guest = TSharp([
            0x0509_0000,
            0xca90_0008,
            0x03ff_c1ff,
            0x9099_3fac,
            0,
            0x0070_0090,
            0,
            0,
        ]);
        let extent = [2048, 4096];
        let base = guest.base_field();
        let (layout, bytes) = world_bc1_layout(guest, base, extent).unwrap();
        assert_eq!(bytes, 0x30000);
        assert_eq!(
            (layout.mips[3].offset, layout.mips[3].size),
            (0x10000, 0x20000)
        );
        assert_eq!(layout.mips[2].offset, bytes);
        let mut incompatible = guest;
        incompatible.0[3] = (incompatible.0[3] & !(0x1f << 20)) | (tile::S_4KB << 20);
        assert!(world_bc1_layout(incompatible, base, extent).is_err());
    }

    #[test]
    fn measured_bc3_srgb_preserves_full_and_partial_mip_views() {
        for (base_level, prefix) in [(0, 0x160000), (1, 0x60000), (2, 0x20000), (3, 0x10000)] {
            let raw = [
                0x04f5_4000,
                0xcae0_0008,
                0x00ff_c0ff,
                0x9098_0fac | (base_level << 12),
                0,
                0x0070_0080,
                0,
                0,
            ];
            let descriptor = TSharp(raw);
            let data = vec![0xa2; prefix];
            let source = |bytes| TargetSource {
                guest_base: descriptor.base_field(),
                width: 1024,
                height: 1024,
                pixels: PixelSource::GuestTiled(bytes),
            };
            assert_eq!(
                TextureUpload::block_compressed_capture_bytes(
                    raw,
                    descriptor.base_field(),
                    [1024; 2]
                )
                .unwrap(),
                prefix as u64
            );
            let upload = TextureUpload::new_block_compressed(raw, source(&data)).unwrap();
            assert_eq!(upload.bytes().len(), 0x160000);
            assert_eq!(&upload.bytes()[..prefix], &data);
            assert!(upload.bytes()[prefix..].iter().all(|&byte| byte == 0));
            let host = HOST & !0xffff;
            let native = TSharp(upload.descriptor_at(host, 0x160000).unwrap());
            assert_eq!(native.base_field(), host);
            assert_eq!(native.format(), BC3_SRGB);
            assert_eq!(native.tile_mode(), tile::S_64KB);
            assert_eq!([native.width(), native.height()], [1024, 1024]);
            assert_eq!(
                [native.base_level(), native.last_level(), native.max_mip()],
                [base_level, 8, 8]
            );
            assert_eq!(native.dst_sel(), IDENTITY_SELECTORS);
            assert!(
                TextureUpload::new_block_compressed(raw, source(&data[..prefix - 16])).is_err()
            );
        }
    }

    #[test]
    fn measured_bc3_srgb_four_kib_tiles_keep_the_visible_mips() {
        for (base_address, base_mip, prefix) in
            [(0x004f_a8a0, 1, 0x16000), (0x0438_e080, 2, 0x6000)]
        {
            let raw = [
                base_address,
                0xcae0_0008,
                0x007f_c07f,
                0x9057_0fac | base_mip << 12,
                0,
                0x0070_0070,
                0,
                0,
            ];
            let guest_base = TSharp(raw).base_field();
            let data = vec![0xe7; prefix];
            let source = |bytes| TargetSource {
                guest_base,
                width: 512,
                height: 512,
                pixels: PixelSource::GuestTiled(bytes),
            };
            assert_eq!(
                TextureUpload::block_compressed_capture_bytes(raw, guest_base, [512; 2]).unwrap(),
                prefix as u64
            );
            assert!(TextureUpload::new_block_compressed(raw, source(&data[..prefix - 1])).is_err());
            let upload = TextureUpload::new_block_compressed(raw, source(&data)).unwrap();
            assert_eq!(upload.bytes().len(), 0x56000);
            assert_eq!(&upload.bytes()[..prefix], &data);
            assert!(upload.bytes()[prefix..].iter().all(|&byte| byte == 0));
            let native = TSharp(upload.descriptor_at(HOST & !0xfff, 0x56000).unwrap());
            assert_eq!(native.format(), BC3_SRGB);
            assert_eq!(native.tile_mode(), tile::S_4KB);
            assert_eq!(
                [native.base_level(), native.last_level(), native.max_mip()],
                [base_mip, 7, 7]
            );
            assert_eq!(native.dst_sel(), IDENTITY_SELECTORS);
        }
    }

    #[test]
    fn measured_bc5_sixty_four_kib_tiles_keep_the_visible_mips_and_selectors() {
        for (base, level, prefix) in [(0x048f_8000, 2, 0x20000), (0x0060_a000, 3, 0x10000)] {
            let raw = [
                base,
                0xcb10_0008,
                0x00ff_c0ff,
                0x9098_022c | level << 12,
                0,
                0x0070_0080,
                0,
                0,
            ];
            let guest_base = TSharp(raw).base_field();
            assert_eq!(
                TextureUpload::block_compressed_capture_bytes(raw, guest_base, [1024; 2]).unwrap(),
                prefix as u64
            );
            let data = vec![0xc3; prefix];
            let upload = TextureUpload::new_block_compressed(
                raw,
                TargetSource {
                    guest_base,
                    width: 1024,
                    height: 1024,
                    pixels: PixelSource::GuestTiled(&data),
                },
            )
            .unwrap();
            assert_eq!(upload.bytes().len(), 0x160000);
            assert_eq!(&upload.bytes()[..data.len()], &data);
            assert!(upload.bytes()[data.len()..].iter().all(|&byte| byte == 0));
            let native = TSharp(upload.descriptor_at(HOST & !0xffff, 0x160000).unwrap());
            assert_eq!(native.format(), BC5_UNORM);
            assert_eq!(native.tile_mode(), tile::S_64KB);
            assert_eq!(
                [native.base_level(), native.last_level(), native.max_mip()],
                [level, 8, 8]
            );
            assert_eq!(native.dst_sel(), 0x22c);
        }
    }

    #[test]
    fn measured_bc7_chains_keep_tile_bytes_and_mip_bounds() {
        const HOST_4KB: u64 = HOST & !0xfff;
        // Unique descriptor shapes and their complete footprints from the indexed capture.
        for (extent, last, pitch, bytes) in [
            ([2048, 512], 7, 8192, 1_409_024),
            ([2048, 1024], 8, 8192, 2_801_664),
            ([1024, 1024], 8, 4096, 1_400_832),
            ([512, 128], 5, 2048, 98_304),
            ([512, 256], 6, 2048, 180_224),
            ([512, 1024], 7, 2048, 700_416),
        ] {
            let [width, height] = extent;
            let raw = bc7_descriptor(width, height, last);
            let data = vec![0x42; bytes];
            let upload = TextureUpload::new_bc7_packed(
                raw,
                TargetSource {
                    guest_base: GUEST,
                    width,
                    height,
                    pixels: PixelSource::GuestTiled(&data),
                },
            )
            .unwrap();
            assert_eq!(upload.row_pitch(), pitch);
            assert!(std::ptr::eq(upload.bytes().as_ptr(), data.as_ptr()));
            let native = TSharp(upload.descriptor_at(HOST_4KB, bytes as u64).unwrap());
            assert_eq!(native.base_field(), HOST_4KB);
            assert_eq!([native.width(), native.height()], extent);
            assert_eq!(
                [native.base_level(), native.last_level(), native.max_mip()],
                [0, last, last]
            );
            assert_eq!(native.0[3], raw[3]);
            assert_eq!(native.format(), BC7_UNORM);
            assert_eq!(native.0[2] >> 31, 1);
            assert_eq!(native.0[5], 4 << 20 | last << 4);
            assert!(upload.descriptor_at(HOST_4KB + 256, bytes as u64).is_err());
            assert!(upload.descriptor_at(HOST_4KB, bytes as u64 - 1).is_err());
        }
    }

    #[test]
    fn bc7_requires_complete_storage_for_a_supported_view() {
        let raw = bc7_descriptor(512, 128, 5);
        let data = vec![0; 98_304 + 1];
        let capture = |bytes| TargetSource {
            guest_base: GUEST,
            width: 512,
            height: 128,
            pixels: PixelSource::GuestTiled(bytes),
        };
        assert!(TextureUpload::new_bc7_packed(raw, capture(&data[..4096])).is_err());
        assert!(TextureUpload::new_bc7_packed(raw, capture(&data)).is_err());
        for (index, mask) in [
            (1, 1 << 20), // Different format.
            (3, 1 << 20), // Different tile mode.
            (3, 1 << 15), // Base mip above the last mip.
            (3, 1 << 19), // Last mip above the physical mip bounds.
            (4, 1 << 13), // Custom pitch.
            (5, 1 << 26), // Sparse texture.
            (6, 1 << 21), // DCC enable.
            (7, 1),       // DCC metadata address.
        ] {
            let mut descriptor = raw;
            descriptor[index] ^= mask;
            assert!(TextureUpload::new_bc7_packed(descriptor, capture(&data[..98_304])).is_err());
        }
        assert!(
            TextureUpload::new_bc7_packed(bc7_descriptor(512, 128, 15), capture(&data[..98_304]))
                .is_err()
        );
        let mut wrong_source = capture(&data[..98_304]);
        wrong_source.guest_base += 4096;
        assert!(TextureUpload::new_bc7_packed(raw, wrong_source).is_err());
    }

    #[test]
    fn bc7_mesh_chains_match_raphael_addrlib_through_the_tail() {
        // Mesa AddrLib ADDR_FMT_BC7, checked on the 16-pipe non-RB+ guest model
        // and Raphael/RB+. Hashes cover the addresses of all 4×4 blocks in row order.
        for (mode, side, levels, tail, bytes, reference) in [
            (tile::S_4KB, 512, 8, 4, 0x56_000, 10169231815166731705),
            (tile::S_64KB, 1024, 9, 3, 0x160_000, 6723245762450109987),
        ] {
            for format in [BC7_UNORM, BC7_SRGB] {
                let format = tile::format(format).unwrap();
                let surface = Surface::new_2d(mode, format, side, side, 1, levels);
                let layout = Layout::new(&surface).unwrap();
                assert_eq!(layout.first_tail_level, tail);
                assert_eq!(layout.total_size, bytes);
                let mut hash = 0xcbf29ce484222325u64;
                for (level, mip) in layout.mips.iter().enumerate() {
                    for y in 0..mip.rows {
                        for x in 0..mip.cols {
                            for byte in layout.offset(level as u32, x, y, 0).to_le_bytes() {
                                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                            }
                        }
                    }
                }
                assert_eq!(hash, reference);
            }
        }
    }

    #[test]
    fn mesh_bc7_upload_preserves_formats_modes_mip_bounds_and_backing() {
        let cases = [
            // Format, BC7 tile mode, and mip view from the two measured mesh draws.
            (
                0x044c_b8a0,
                0xcb50_0008,
                0x007f_c07f,
                0x9057_0fac,
                512,
                0,
                7,
                0x56_000,
                0x56_000,
            ),
            (
                0x044c_f0a0,
                0xcb60_0008,
                0x007f_c07f,
                0x9057_0fac,
                512,
                0,
                7,
                0x56_000,
                0x56_000,
            ),
            (
                0x044d_4000,
                0xcb50_0008,
                0x00ff_c0ff,
                0x9098_0fac,
                1024,
                0,
                8,
                0x160_000,
                0x160_000,
            ),
            (
                0x044d_6000,
                0xcb60_0008,
                0x00ff_c0ff,
                0x9098_2fac,
                1024,
                2,
                8,
                0x20_000,
                0x160_000,
            ),
        ];
        for (lo, hi, dims, view, side, base, max, captured, full) in cases {
            let raw = [lo, hi, dims, view, 0, PERF_MOD_FIELD | max << 4, 0, 0];
            let source_view = TSharp(raw);
            let guest_base = source_view.base_field();
            let source = |data| TargetSource {
                guest_base,
                width: side,
                height: side,
                pixels: PixelSource::GuestTiled(data),
            };
            assert_eq!(
                TextureUpload::bc7_capture_bytes(raw, guest_base, [side; 2]).unwrap(),
                captured as u64
            );
            let data = vec![0x42; full];
            let prepared = TextureUpload::new_bc7_packed(raw, source(&data[..captured])).unwrap();
            assert_eq!(&prepared.bytes()[..captured], &data[..captured]);
            assert_eq!(prepared.bytes().len(), full);
            assert!(prepared.bytes()[captured..].iter().all(|&byte| byte == 0));
            assert!(TextureUpload::new_bc7_packed(raw, source(&data[..captured - 1])).is_err());
            let complete = TextureUpload::new_bc7_packed(raw, source(&data)).unwrap();
            assert!(std::ptr::eq(complete.bytes().as_ptr(), data.as_ptr()));

            let host = HOST & !0xffff;
            let native = TSharp(prepared.descriptor_at(host, full as u64).unwrap());
            assert_eq!(native.base_field(), host);
            assert_eq!(native.format(), source_view.format());
            assert_eq!(native.tile_mode(), source_view.tile_mode());
            assert_eq!(native.dst_sel(), source_view.dst_sel());
            assert_eq!(
                [native.base_level(), native.last_level(), native.max_mip()],
                [base, max, max]
            );
            assert!(prepared.descriptor_at(host, (full - 1) as u64).is_err());
        }
    }

    #[test]
    fn captured_r8_planes_preserve_extent_selectors_and_complete_row_storage() {
        for (base, dimensions, width_height, pitch, bytes) in [
            (0x0607_0000, [3840, 2160], 0x021b_c3bf, 3840, 8_294_400),
            (0x0606_8000, [1920, 1080], 0x010d_c1df, 2048, 2_211_840),
        ] {
            let raw = [
                base,
                0xc010_0008,
                width_height,
                0x9000_0204,
                0,
                0x0070_0000,
                0,
                0,
            ];
            let [width, height] = dimensions;
            let data = vec![0xa5; bytes];
            let upload = TextureUpload::new_linear_r8(
                raw,
                TargetSource {
                    guest_base: (8 << 40) | (u64::from(base) << 8),
                    width,
                    height,
                    pixels: PixelSource::GuestTiled(&data),
                },
            )
            .unwrap();
            assert_eq!(upload.row_pitch(), pitch);
            assert_eq!(upload.bytes().len(), bytes);
            assert!(std::ptr::eq(upload.bytes().as_ptr(), data.as_ptr()));

            let native = TSharp(upload.descriptor_at(HOST, bytes as u64).unwrap());
            assert_eq!(native.base_field(), HOST);
            assert_eq!([native.width(), native.height()], dimensions);
            assert_eq!(native.format(), R8_UNORM);
            assert_eq!(native.dst_sel(), R_PLANE_SELECTORS);
            assert_eq!(
                native.0[2..],
                [
                    width_height | RESOURCE_LEVEL,
                    0x9000_0204,
                    0,
                    0x0040_0000,
                    0,
                    0
                ]
            );
            assert!(upload.descriptor_at(HOST, bytes as u64 - 1).is_err());
        }
    }

    #[test]
    fn linear_r8_rejects_incomplete_oversized_or_incompatible_capture() {
        let [width, height] = [257, 2];
        let raw = descriptor(width, height, tile::LINEAR, R8_UNORM, R_PLANE_SELECTORS);
        let data = [0u8; 1025]; // Two 512-byte rows plus one byte.
        let source = |pixels| TargetSource {
            guest_base: GUEST,
            width,
            height,
            pixels,
        };
        for data in [
            &data[..width as usize * height as usize],
            &data[..1023],
            &data[..],
        ] {
            assert!(
                TextureUpload::new_linear_r8(raw, source(PixelSource::GuestTiled(data))).is_err()
            );
        }
        let pixels = || PixelSource::GuestTiled(&data[..1024]);
        assert!(TextureUpload::new_linear_r8(raw, source(pixels())).is_ok());
        for (word, bits) in [
            (1, 1 << 20),              // mismatched format
            (3, 1),                    // different component selectors
            (3, 1 << 16),              // extra mip
            (3, tile::R_X_64KB << 20), // different tiling
            (3, 1 << 28),              // different type
            (4, 511),                  // custom pitch
            (5, 1 << 4),               // extra physical mip
            (6, 1 << 21),              // DCC enabled
            (7, 1),                    // nonzero metadata address
        ] {
            let mut bad = raw;
            bad[word] ^= bits;
            assert!(TextureUpload::new_linear_r8(bad, source(pixels())).is_err());
        }
        assert!(TextureUpload::new(raw, source(pixels())).is_err());
        assert!(
            TextureUpload::new_linear_r8(raw, source(PixelSource::ResolvedRgba8(&data[..1024])))
                .is_err()
        );
        let mut wrong_source = source(pixels());
        wrong_source.guest_base += 256;
        assert!(TextureUpload::new_linear_r8(raw, wrong_source).is_err());
    }

    #[test]
    fn resolved_readback_preserves_dimensions_channels_and_srgb() {
        let (width, height) = (65, 3);
        let data: Vec<u8> = (0..width * height * 4).map(|i| i as u8).collect();
        let raw = descriptor(width, height, tile::R_X_64KB, RGBA8_SRGB, ZYXW);
        let upload = TextureUpload::new(
            raw,
            TargetSource {
                guest_base: GUEST,
                width,
                height,
                pixels: PixelSource::ResolvedRgba8(&data),
            },
        )
        .unwrap();
        assert_eq!(upload.row_pitch(), 512);
        assert_eq!(upload.bytes().len(), 1536);
        for (expected, row) in data.chunks_exact(260).zip(upload.bytes().chunks_exact(512)) {
            assert_eq!(expected, &row[..260]);
            assert!(row[260..].iter().all(|&byte| byte == 0));
        }

        let native = TSharp(upload.descriptor_at(HOST, 4096).unwrap());
        assert_eq!(native.base_field(), HOST);
        assert_eq!((native.width(), native.height()), (width, height));
        assert_eq!(native.format(), RGBA8_SRGB);
        assert_eq!(native.dst_sel(), ZYXW);
        assert_eq!(native.tile_mode(), tile::LINEAR);
        assert_eq!(native.0[2] >> 31, 1);
        assert!(upload.descriptor_at(HOST + 1, 4096).is_err());
        assert!(upload.descriptor_at(HOST, 1535).is_err());
        assert!(upload.descriptor_at(ADDRESS_LIMIT - 256, 4096).is_err());
    }

    #[test]
    fn checked_tiled_capture_matches_resolved_readback_including_pipe_xor() {
        let (width, height) = (13, 9);
        let mut raw = descriptor(width, height, tile::R_X_64KB, RGBA8_UNORM, XYZW);
        raw[0] |= 0x42; // Pipe-bank XOR occupies the low byte of an R_X address field.
        let guest = TSharp(raw);
        let surface = guest
            .surface(tile::format(RGBA8_UNORM).unwrap(), 1, 1)
            .unwrap();
        let mut levels = surface.blank_levels().unwrap();
        for (i, byte) in levels[0].data.iter_mut().enumerate() {
            *byte = (i * 7 + 3) as u8;
        }
        let tiled = tile::tile(&surface, &levels).unwrap();
        let capture = |pixels| TargetSource {
            guest_base: GUEST,
            width,
            height,
            pixels,
        };
        let converted = TextureUpload::new(raw, capture(PixelSource::GuestTiled(&tiled))).unwrap();
        let plain =
            TextureUpload::new(raw, capture(PixelSource::ResolvedRgba8(&levels[0].data))).unwrap();
        assert_eq!(converted.bytes(), plain.bytes());
        let some_texels_missing = Layout::new(&surface).unwrap().used_size() as usize - 1;
        assert!(
            TextureUpload::new(
                raw,
                capture(PixelSource::GuestTiled(&tiled[..some_texels_missing]))
            )
            .is_err()
        );
        let mut wrong_source = capture(PixelSource::GuestTiled(&tiled));
        wrong_source.guest_base = guest.base_field();
        assert!(TextureUpload::new(raw, wrong_source).is_err());
    }

    #[test]
    fn dcc_requires_a_resolved_producer() {
        let mut raw = descriptor(64, 2, tile::R_X_64KB, RGBA8_UNORM, XYZW);
        raw[6] = (1 << 21) | (0x55 << 24);
        raw[7] = 0x1234;
        let data = [42; 512];
        let source = |pixels| TargetSource {
            guest_base: GUEST,
            width: 64,
            height: 2,
            pixels,
        };
        let error = TextureUpload::new(raw, source(PixelSource::GuestTiled(&data)))
            .err()
            .unwrap();
        assert!(error.contains("unresolved DCC"));

        let resolved = TextureUpload::new(raw, source(PixelSource::ResolvedRgba8(&data))).unwrap();
        assert!(std::ptr::eq(resolved.bytes().as_ptr(), data.as_ptr()));
        assert_eq!(resolved.descriptor_at(HOST, 512).unwrap()[6..], [0, 0]);
    }

    #[test]
    fn rejects_incompatible_descriptor_or_producer() {
        let (width, height) = (16, 16);
        let data = [0; 16 * 16 * 4];
        let raw = descriptor(width, height, tile::LINEAR, RGBA8_UNORM, XYZW);
        let source = || TargetSource {
            guest_base: GUEST,
            width,
            height,
            pixels: PixelSource::ResolvedRgba8(&data),
        };
        let mut bad_format = raw;
        bad_format[1] = (bad_format[1] & !(0x1ff << 20)) | 169 << 20; // BC1_UNORM
        let mut mipped = raw;
        mipped[3] |= 1 << 16;
        let mut bad_selector = raw;
        bad_selector[3] = (bad_selector[3] & !7) | 2;
        for descriptor in [bad_format, mipped, bad_selector, [0; 8]] {
            assert!(TextureUpload::new(descriptor, source()).is_err());
        }
        let mut wrong_extent = source();
        wrong_extent.height += 1;
        assert!(TextureUpload::new(raw, wrong_extent).is_err());
        let mut short = source();
        short.pixels = PixelSource::ResolvedRgba8(&data[..data.len() - 1]);
        assert!(TextureUpload::new(raw, short).is_err());
    }
}
