//! The GFX10 image formats a PS5 texture descriptor can name (T# word 1 bits 28:20), and a
//! converter from the common colour formats to 8-bit RGB for viewing.
//!
//! The numbers and names are Mesa's `GFX10_FORMAT` enum; the PS5 uses the same numbers. A packed
//! format's name lists its field widths from the most significant bit down, and its components
//! X, Y, Z, W are those fields from the least significant bit up: 10_11_11 has an 11-bit X in
//! bits 0 to 10, 11_11_10 a 10-bit X in bits 0 to 9, 10_10_10_2 a 2-bit X in bits 0 and 1.

use super::Level;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
    /// Unorm storage, with the sRGB transfer function on X, Y and Z.
    Srgb,
    /// 5_9_9_9: three 9-bit mantissas sharing a 5-bit exponent.
    SharedExponent,
    /// 4x4 texel blocks.
    BlockCompressed,
}

/// One component's bit field inside the little-endian element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Comp {
    pub shift: u8,
    pub bits: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub number: u32,
    pub name: &'static str,
    /// Bytes per element (per texel, or per 4x4 block).
    pub bytes: u32,
    /// Texels along each edge of an element: 1, or 4 for block-compressed formats.
    pub texels: u32,
    pub kind: Kind,
    /// The X, Y, Z, W components in that order; empty where the fields are not components
    /// (block-compressed formats).
    pub comps: &'static [Comp],
}

const fn c(shift: u8, bits: u8) -> Comp {
    Comp { shift, bits }
}

const fn f(number: u32, name: &'static str, bytes: u32, texels: u32, kind: Kind, comps: &'static [Comp]) -> Format {
    Format { number, name, bytes, texels, kind, comps }
}

const NONE: &[Comp] = &[];
const C8: &[Comp] = &[c(0, 8)];
const C8X2: &[Comp] = &[c(0, 8), c(8, 8)];
const C8X4: &[Comp] = &[c(0, 8), c(8, 8), c(16, 8), c(24, 8)];
const C16: &[Comp] = &[c(0, 16)];
const C16X2: &[Comp] = &[c(0, 16), c(16, 16)];
const C16X4: &[Comp] = &[c(0, 16), c(16, 16), c(32, 16), c(48, 16)];
const C32: &[Comp] = &[c(0, 32)];
const C32X2: &[Comp] = &[c(0, 32), c(32, 32)];
const C32X3: &[Comp] = &[c(0, 32), c(32, 32), c(64, 32)];
const C32X4: &[Comp] = &[c(0, 32), c(32, 32), c(64, 32), c(96, 32)];
// X in the low 11 bits, the 10-bit Z on top.
const C10_11_11: &[Comp] = &[c(0, 11), c(11, 11), c(22, 10)];
// The 10-bit X at the bottom, then the 11-bit Y and Z.
const C11_11_10: &[Comp] = &[c(0, 10), c(10, 11), c(21, 11)];
// X in the low 10 bits, the 2-bit W on top.
const C2_10_10_10: &[Comp] = &[c(0, 10), c(10, 10), c(20, 10), c(30, 2)];
// The 2-bit X at the bottom, then the 10-bit Y, Z and W.
const C10_10_10_2: &[Comp] = &[c(0, 2), c(2, 10), c(12, 10), c(22, 10)];
// Mantissas of X, Y, Z, then the shared exponent in the W position.
const C5_9_9_9: &[Comp] = &[c(0, 9), c(9, 9), c(18, 9), c(27, 5)];
const C5_6_5: &[Comp] = &[c(0, 5), c(5, 6), c(11, 5)];
const C1_5_5_5: &[Comp] = &[c(0, 5), c(5, 5), c(10, 5), c(15, 1)];
// The 1-bit X at the bottom, then the 5-bit Y, Z and W.
const C5_5_5_1: &[Comp] = &[c(0, 1), c(1, 5), c(6, 5), c(11, 5)];
const C4X4: &[Comp] = &[c(0, 4), c(4, 4), c(8, 4), c(12, 4)];

use Kind::*;

/// Every format up to 182 except 6E4_FLOAT, the depth-stencil and subsampled formats and the
/// FMASK formats.
#[rustfmt::skip]
pub const FORMATS: &[Format] = &[
    f(1, "8_UNORM", 1, 1, Unorm, C8),
    f(2, "8_SNORM", 1, 1, Snorm, C8),
    f(3, "8_USCALED", 1, 1, Uscaled, C8),
    f(4, "8_SSCALED", 1, 1, Sscaled, C8),
    f(5, "8_UINT", 1, 1, Uint, C8),
    f(6, "8_SINT", 1, 1, Sint, C8),
    f(7, "16_UNORM", 2, 1, Unorm, C16),
    f(8, "16_SNORM", 2, 1, Snorm, C16),
    f(9, "16_USCALED", 2, 1, Uscaled, C16),
    f(10, "16_SSCALED", 2, 1, Sscaled, C16),
    f(11, "16_UINT", 2, 1, Uint, C16),
    f(12, "16_SINT", 2, 1, Sint, C16),
    f(13, "16_FLOAT", 2, 1, Float, C16),
    f(14, "8_8_UNORM", 2, 1, Unorm, C8X2),
    f(15, "8_8_SNORM", 2, 1, Snorm, C8X2),
    f(16, "8_8_USCALED", 2, 1, Uscaled, C8X2),
    f(17, "8_8_SSCALED", 2, 1, Sscaled, C8X2),
    f(18, "8_8_UINT", 2, 1, Uint, C8X2),
    f(19, "8_8_SINT", 2, 1, Sint, C8X2),
    f(20, "32_UINT", 4, 1, Uint, C32),
    f(21, "32_SINT", 4, 1, Sint, C32),
    f(22, "32_FLOAT", 4, 1, Float, C32),
    f(23, "16_16_UNORM", 4, 1, Unorm, C16X2),
    f(24, "16_16_SNORM", 4, 1, Snorm, C16X2),
    f(25, "16_16_USCALED", 4, 1, Uscaled, C16X2),
    f(26, "16_16_SSCALED", 4, 1, Sscaled, C16X2),
    f(27, "16_16_UINT", 4, 1, Uint, C16X2),
    f(28, "16_16_SINT", 4, 1, Sint, C16X2),
    f(29, "16_16_FLOAT", 4, 1, Float, C16X2),
    f(30, "10_11_11_UNORM", 4, 1, Unorm, C10_11_11),
    f(31, "10_11_11_SNORM", 4, 1, Snorm, C10_11_11),
    f(32, "10_11_11_USCALED", 4, 1, Uscaled, C10_11_11),
    f(33, "10_11_11_SSCALED", 4, 1, Sscaled, C10_11_11),
    f(34, "10_11_11_UINT", 4, 1, Uint, C10_11_11),
    f(35, "10_11_11_SINT", 4, 1, Sint, C10_11_11),
    f(36, "10_11_11_FLOAT", 4, 1, Float, C10_11_11),
    f(37, "11_11_10_UNORM", 4, 1, Unorm, C11_11_10),
    f(38, "11_11_10_SNORM", 4, 1, Snorm, C11_11_10),
    f(39, "11_11_10_USCALED", 4, 1, Uscaled, C11_11_10),
    f(40, "11_11_10_SSCALED", 4, 1, Sscaled, C11_11_10),
    f(41, "11_11_10_UINT", 4, 1, Uint, C11_11_10),
    f(42, "11_11_10_SINT", 4, 1, Sint, C11_11_10),
    f(43, "11_11_10_FLOAT", 4, 1, Float, C11_11_10),
    f(44, "10_10_10_2_UNORM", 4, 1, Unorm, C10_10_10_2),
    f(45, "10_10_10_2_SNORM", 4, 1, Snorm, C10_10_10_2),
    f(46, "10_10_10_2_USCALED", 4, 1, Uscaled, C10_10_10_2),
    f(47, "10_10_10_2_SSCALED", 4, 1, Sscaled, C10_10_10_2),
    f(48, "10_10_10_2_UINT", 4, 1, Uint, C10_10_10_2),
    f(49, "10_10_10_2_SINT", 4, 1, Sint, C10_10_10_2),
    f(50, "2_10_10_10_UNORM", 4, 1, Unorm, C2_10_10_10),
    f(51, "2_10_10_10_SNORM", 4, 1, Snorm, C2_10_10_10),
    f(52, "2_10_10_10_USCALED", 4, 1, Uscaled, C2_10_10_10),
    f(53, "2_10_10_10_SSCALED", 4, 1, Sscaled, C2_10_10_10),
    f(54, "2_10_10_10_UINT", 4, 1, Uint, C2_10_10_10),
    f(55, "2_10_10_10_SINT", 4, 1, Sint, C2_10_10_10),
    f(56, "8_8_8_8_UNORM", 4, 1, Unorm, C8X4),
    f(57, "8_8_8_8_SNORM", 4, 1, Snorm, C8X4),
    f(58, "8_8_8_8_USCALED", 4, 1, Uscaled, C8X4),
    f(59, "8_8_8_8_SSCALED", 4, 1, Sscaled, C8X4),
    f(60, "8_8_8_8_UINT", 4, 1, Uint, C8X4),
    f(61, "8_8_8_8_SINT", 4, 1, Sint, C8X4),
    f(62, "32_32_UINT", 8, 1, Uint, C32X2),
    f(63, "32_32_SINT", 8, 1, Sint, C32X2),
    f(64, "32_32_FLOAT", 8, 1, Float, C32X2),
    f(65, "16_16_16_16_UNORM", 8, 1, Unorm, C16X4),
    f(66, "16_16_16_16_SNORM", 8, 1, Snorm, C16X4),
    f(67, "16_16_16_16_USCALED", 8, 1, Uscaled, C16X4),
    f(68, "16_16_16_16_SSCALED", 8, 1, Sscaled, C16X4),
    f(69, "16_16_16_16_UINT", 8, 1, Uint, C16X4),
    f(70, "16_16_16_16_SINT", 8, 1, Sint, C16X4),
    f(71, "16_16_16_16_FLOAT", 8, 1, Float, C16X4),
    f(72, "32_32_32_UINT", 12, 1, Uint, C32X3),
    f(73, "32_32_32_SINT", 12, 1, Sint, C32X3),
    f(74, "32_32_32_FLOAT", 12, 1, Float, C32X3),
    f(75, "32_32_32_32_UINT", 16, 1, Uint, C32X4),
    f(76, "32_32_32_32_SINT", 16, 1, Sint, C32X4),
    f(77, "32_32_32_32_FLOAT", 16, 1, Float, C32X4),
    f(128, "8_SRGB", 1, 1, Srgb, C8),
    f(129, "8_8_SRGB", 2, 1, Srgb, C8X2),
    f(130, "8_8_8_8_SRGB", 4, 1, Srgb, C8X4),
    f(132, "5_9_9_9_FLOAT", 4, 1, SharedExponent, C5_9_9_9),
    f(133, "5_6_5_UNORM", 2, 1, Unorm, C5_6_5),
    f(134, "1_5_5_5_UNORM", 2, 1, Unorm, C1_5_5_5),
    f(135, "5_5_5_1_UNORM", 2, 1, Unorm, C5_5_5_1),
    f(136, "4_4_4_4_UNORM", 2, 1, Unorm, C4X4),
    f(169, "BC1_UNORM", 8, 4, BlockCompressed, NONE),
    f(170, "BC1_SRGB", 8, 4, BlockCompressed, NONE),
    f(171, "BC2_UNORM", 16, 4, BlockCompressed, NONE),
    f(172, "BC2_SRGB", 16, 4, BlockCompressed, NONE),
    f(173, "BC3_UNORM", 16, 4, BlockCompressed, NONE),
    f(174, "BC3_SRGB", 16, 4, BlockCompressed, NONE),
    f(175, "BC4_UNORM", 8, 4, BlockCompressed, NONE),
    f(176, "BC4_SNORM", 8, 4, BlockCompressed, NONE),
    f(177, "BC5_UNORM", 16, 4, BlockCompressed, NONE),
    f(178, "BC5_SNORM", 16, 4, BlockCompressed, NONE),
    f(179, "BC6_UFLOAT", 16, 4, BlockCompressed, NONE),
    f(180, "BC6_SFLOAT", 16, 4, BlockCompressed, NONE),
    f(181, "BC7_UNORM", 16, 4, BlockCompressed, NONE),
    f(182, "BC7_SRGB", 16, 4, BlockCompressed, NONE),
];

/// Looks a format up by its number in the T#.
pub fn format(number: u32) -> Option<&'static Format> {
    FORMATS.iter().find(|f| f.number == number)
}

/// Looks a format up by name, such as "8_8_8_8_UNORM".
pub fn format_named(name: &str) -> Option<&'static Format> {
    FORMATS.iter().find(|f| f.name == name)
}

/// The T#'s DST_SEL field (word 3 bits 11:0) that passes X, Y, Z, W through as R, G, B, A.
pub const DST_SEL_XYZW: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;

/// How [`to_rgb8`] turns values into display bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// DST_SEL as in the T#: three bits each for R, G, B, A choosing 0, 1, or X, Y, Z, W
    /// (values 0, 1, 4, 5, 6, 7).
    pub dst_sel: u32,
    /// Float formats only: multiplies the value before it is mapped to the display range.
    pub exposure: f32,
    /// Float formats only: map with v / (1 + v) instead of clamping at 1.
    pub compress: bool,
}

impl Default for View {
    fn default() -> View {
        View { dst_sel: DST_SEL_XYZW, exposure: 1.0, compress: false }
    }
}

fn half(h: u32) -> f32 {
    let (sign, exponent, mantissa) = (h >> 15 & 1, h >> 10 & 0x1f, h & 0x3ff);
    let magnitude = match exponent {
        0 => mantissa as f32 * 2f32.powi(-24),
        31 => {
            if mantissa == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + mantissa as f32 / 1024.0) * 2f32.powi(exponent as i32 - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// The unsigned small floats of the packed formats: a 5-bit exponent over a 6-bit (11-bit
/// field) or 5-bit (10-bit field) mantissa.
fn small_float(v: u32, bits: u8) -> f32 {
    let mantissa_bits = bits as u32 - 5;
    let (exponent, mantissa) = (v >> mantissa_bits & 0x1f, v & ((1 << mantissa_bits) - 1));
    let scale = (1u32 << mantissa_bits) as f32;
    match exponent {
        0 => mantissa as f32 / scale * 2f32.powi(-14),
        31 => {
            if mantissa == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + mantissa as f32 / scale) * 2f32.powi(exponent as i32 - 15),
    }
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

impl Format {
    /// Whether [`Format::decode`] and [`to_rgb8`] handle this format: the unorm, sRGB, float
    /// and shared-exponent colour formats with elements of a power-of-two size.
    pub fn viewable(&self) -> bool {
        matches!(self.kind, Unorm | Srgb | Float | SharedExponent) && !self.comps.is_empty() && self.bytes.is_power_of_two()
    }

    /// Whether [`to_rgb8`] treats the values as linear light of unbounded range.
    pub fn is_hdr(&self) -> bool {
        matches!(self.kind, Float | SharedExponent)
    }

    /// The X, Y, Z, W values of one element as a shader reads them: unorm in 0..1, sRGB
    /// converted to linear, floats as they are, 5_9_9_9 as its three values. Components the
    /// format lacks read 0, 0, 0, 1.
    pub fn decode(&self, element: &[u8]) -> Option<[f32; 4]> {
        if !self.viewable() || element.len() < self.bytes as usize {
            return None;
        }
        let mut raw = [0u8; 16];
        raw[..self.bytes as usize].copy_from_slice(&element[..self.bytes as usize]);
        let raw = u128::from_le_bytes(raw);
        let mut out = [0.0, 0.0, 0.0, 1.0];
        if self.kind == SharedExponent {
            // Three 9-bit mantissas without a hidden bit, scaled by 2^(exponent - 15 - 9).
            let scale = 2f32.powi((raw >> 27) as i32 - 24);
            for (i, comp) in self.comps.iter().take(3).enumerate() {
                out[i] = ((raw >> comp.shift) as u32 & 0x1ff) as f32 * scale;
            }
            return Some(out);
        }
        for (i, comp) in self.comps.iter().enumerate() {
            let v = (raw >> comp.shift) as u32 & (((1u64 << comp.bits) - 1) as u32);
            out[i] = match (self.kind, comp.bits) {
                (Float, 32) => f32::from_bits(v),
                (Float, 16) => half(v),
                (Float, bits) => small_float(v, bits),
                (Srgb, bits) if i < 3 => srgb_to_linear(v as f32 / ((1u64 << bits) - 1) as f32),
                (_, bits) => v as f32 / ((1u64 << bits) - 1) as f32,
            };
        }
        Some(out)
    }
}

/// One slice of a level as `width * height` RGB byte triples, top row first.
///
/// Unorm values are shown as stored (value * 255). sRGB formats are shown as stored too, since
/// their bytes are already display-encoded (W, which has no transfer function, included).
/// Float and 5_9_9_9 values are taken as linear light: multiplied by the exposure, clamped or
/// compressed into 0..1, then sRGB-encoded. NaN shows as black.
pub fn to_rgb8(format: &Format, level: &Level, slice: u32, view: &View) -> Result<Vec<u8>, String> {
    if !format.viewable() {
        return Err(format!("no RGB view of format {} ({})", format.number, format.name));
    }
    if level.bytes != format.bytes || slice >= level.slices {
        return Err(format!(
            "the level has {}-byte elements and {} slices; format {} has {}-byte elements, slice {slice} was asked for",
            level.bytes, level.slices, format.name, format.bytes
        ));
    }
    let mut out = Vec::with_capacity(level.cols as usize * level.rows as usize * 3);
    for element in level.slice(slice).chunks_exact(format.bytes as usize) {
        let v = format.decode(element).unwrap();
        for channel in 0..3 {
            // The value, and whether `decode` took it through the sRGB transfer function.
            let (value, decoded_srgb) = match view.dst_sel >> (3 * channel) & 7 {
                0 => (0.0, false),
                1 => (1.0, false),
                n @ 4..=7 => (v[n as usize - 4], format.kind == Srgb && n < 7),
                n => return Err(format!("DST_SEL value {n}")),
            };
            let shown = match format.kind {
                Float | SharedExponent => {
                    let scaled = (value * view.exposure).max(0.0);
                    let mapped = if view.compress { scaled / (1.0 + scaled) } else { scaled.min(1.0) };
                    if mapped.is_nan() { 0.0 } else { linear_to_srgb(mapped) }
                }
                _ if decoded_srgb => linear_to_srgb(value),
                _ => value,
            };
            out.push((shown.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
    }
    Ok(out)
}

/// A binary PPM file of RGB byte triples.
pub fn ppm(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let mut out = format!("P6 {width} {height} 255\n").into_bytes();
    out.extend_from_slice(rgb);
    out
}
