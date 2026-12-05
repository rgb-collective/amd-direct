//! Checked inputs for the ordered NGG geometry stage.

#[path = "geometry_ace_grouped.rs"]
pub(super) mod ace_grouped;
#[path = "geometry_907e.rs"]
pub(super) mod gs907e;
#[path = "geometry_decal.rs"]
pub(super) mod decal;
#[path = "geometry_dual_atlas.rs"]
pub(super) mod dual_atlas;
#[path = "geometry_eaf9.rs"] // Scratch leaf pending exact ordered fixture and runtime routing.
pub(super) mod eaf9;
#[path = "geometry_external.rs"]
mod external;
#[path = "geometry_indirect_dither.rs"]
pub(super) mod indirect_dither;
#[path = "geometry_legacy.rs"]
pub(super) mod legacy;
pub(super) use external::{
    validate_geometry_3ff2, validate_geometry_342b, validate_geometry_7aae, validate_geometry_bb19,
};
#[path = "geometry_f7ca.rs"]
mod f7ca;
pub(super) use f7ca::{F7caChecks, validate_geometry_74df, validate_geometry_93f3, validate_geometry_f7ca};
#[path = "geometry_9302.rs"]
mod gs9302;
pub(super) use gs9302::validate_geometry_9302;
#[path = "geometry_7f03.rs"]
mod gs7f03;
pub(super) use gs7f03::validate_geometry_7f03;
#[path = "geometry_8661.rs"]
mod gs8661;
pub(super) use gs8661::validate_geometry_8661;
#[path = "geometry_9546.rs"]
pub(super) mod gs9546;
#[path = "geometry_5aaf.rs"]
pub(super) mod gs5aaf;
#[path = "geometry_a209.rs"]
pub(super) mod a209;
#[path = "geometry_53ef.rs"]
pub(super) mod gs53ef;
#[path = "geometry_175d.rs"]
pub(super) mod gs175d;
#[path = "geometry_5a3d.rs"]
pub(super) mod gs5a3d;
pub(super) use gs5a3d::prepare_5a3d;
#[path = "geometry_a57e.rs"]
pub(super) mod a57e;

#[path = "geometry_5dee.rs"]
pub(super) mod gs5dee;

use super::{OrderedMeshCheck, PaletteRowSelector, WorldPaletteRow, pixel::PixelTexture};
#[path = "geometry_6dce.rs"]
pub(super) mod gs6dce;
use crate::{
    guest_mrt_shader::matches_shader,
    guest_resources::MAX_CAPTURE_BYTES,
    guest_texture::TSharp,
    isa::{self, Format, rdna2},
    tile,
};
use std::{collections::BTreeSet, ops::Range, sync::OnceLock};

const GS_DWORDS: usize = 744;
const SECONDARY_SELECTOR_RECORDS: u32 = 350;
const DEBUG_BRANCH: usize = 0x1f8 / 4;
const RETAIL_DWORDS: usize = 0xb14 / 4;
const NATIVE_DWORDS: usize = 981;
const ORIGINAL_SHA: [u8; 32] = [
    0x1e, 0xde, 0x2f, 0x9c, 0x72, 0x33, 0x30, 0xbe, 0x03, 0xd2, 0x75, 0xe6, 0x23, 0x44, 0x46, 0xdb,
    0x7b, 0xe3, 0x3e, 0xab, 0x89, 0x32, 0x47, 0xc0, 0x25, 0x40, 0x49, 0x0b, 0xd5, 0xb8, 0xb1, 0x0c,
];
const NATIVE_SHA: [u8; 32] = [
    0x83, 0x0f, 0xb1, 0x9b, 0x59, 0x41, 0x3c, 0x0c, 0xa7, 0x9b, 0x26, 0xca, 0x9d, 0x8e, 0xfc, 0x35,
    0x0b, 0x57, 0x76, 0x73, 0x31, 0xac, 0x4f, 0xde, 0xd3, 0xd6, 0x0c, 0x2f, 0xcc, 0x9f, 0x25, 0x29,
];
const LIMIT: u64 = 1 << 48;
const MAX_POINTS: u32 = 128;
const MAX_PACKED_BYTES: u64 = 256 * 1024;
pub const GS8541_MAX_ORDERED_POINTS: u32 = 256;
pub const GS8541_MAX_PACKED_BYTES: u64 = 1024 * 1024;
const RAW: u32 = 0x3000_5004;
const RECORDS: u32 = 0x5204;
const LIST_RECORDS: u32 = 0x14204;

pub(super) struct GeometryInput {
    pub(super) guest_va: u64,
    pub(super) bytes: Vec<u8>,
}

pub(super) struct GeometryTexture {
    pub(super) descriptor_guest_va: u64,
    pub(super) descriptor: [u32; 8],
    pub(super) guest_va: u64,
    pub(super) bytes: Vec<u8>,
}

pub(super) struct GeometryPlan {
    pub(super) code: Vec<u32>,
    pub(super) inputs: Vec<GeometryInput>,
    pub(super) texture: Option<GeometryTexture>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeometryProgram {
    Gs8541,
    Gs3E75,
    Gs6Bf1,
    GsE075,
    Gs342b,
    Gs7Aae,
    Gs3Ff2,
    GsF7ca,
    Gs93f3,
    Gs74df,
    Gs9302,
    Gs6Dce,
    Gs7F03,
    Gs8661,
    GsA57e,
    Gs5A3d,
    GsBb19,
}

fn lower(text: &[u32], program: GeometryProgram) -> Result<Vec<u32>, String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_3E75: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_6BF1: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_E075: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_7AAE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_342B: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_3FF2: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_74DF: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_93F3: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_F7CA: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_6DCE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_9302: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_7F03: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_8661: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_A57E: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_5A3D: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static NATIVE_BB19: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    let debug_branch = match program {
        GeometryProgram::GsF7ca | GeometryProgram::Gs93f3 | GeometryProgram::Gs74df
        | GeometryProgram::GsA57e => 0x418 / 4,
        GeometryProgram::Gs9302 | GeometryProgram::Gs6Dce => 0x348 / 4,
        GeometryProgram::Gs7F03 => 0x350 / 4,
        GeometryProgram::Gs8661 => 0x414 / 4,
        _ => DEBUG_BRANCH,
    };

    let (words, retail, debug_delta, original_sha, lowered_words, lowered_sha, stats, cache) =
        match program {
            GeometryProgram::Gs3E75 => (
                744,
                0xb1c / 4,
                0x248,
                [
                    0x38, 0x7b, 0x0b, 0xd7, 0x5c, 0x7c, 0xd6, 0xe5, 0x8d, 0xa1, 0x53, 0x22, 0x86, 0xd2, 0x0f, 0x16,
                    0x90, 0x8e, 0xd1, 0x84, 0x0c, 0x2d, 0xc7, 0x60, 0x03, 0x49, 0x87, 0x5f, 0xec, 0xe4, 0x60, 0x31,
                ],
                983,
                [
                    0xe8, 0x17, 0x6b, 0x2e, 0x53, 0x51, 0xe1, 0x90, 0x17, 0x3a, 0x65, 0x99, 0x2c, 0xa6, 0x6a, 0xe6,
                    0x71, 0x1a, 0xff, 0x5e, 0x3e, 0x28, 0x89, 0x8e, 0x71, 0x9f, 0x8b, 0x31, 0xb5, 0x72, 0x1c, 0x34,
                ],
                (39, 90, 15, 0, 0),
                &NATIVE_3E75,
            ),
            GeometryProgram::Gs8541 => (
                GS_DWORDS,
                RETAIL_DWORDS,
                0x246,
                ORIGINAL_SHA,
                NATIVE_DWORDS,
                NATIVE_SHA,
                (35, 90, 15, 0, 0),
                &NATIVE,
            ),
            GeometryProgram::Gs6Bf1 => (
                800,
                0xbf4 / 4,
                0x27e,
                [
                    0xbe, 0x88, 0xc2, 0x64, 0x78, 0xf5, 0xbd, 0xce, 0x2c, 0xf7, 0xaf, 0xf4, 0xba,
                    0x70, 0x4d, 0x29, 0xa8, 0x6b, 0xaf, 0x75, 0xa6, 0xc8, 0x46, 0x7e, 0x8d, 0xef,
                    0xcc, 0x88, 0x54, 0x51, 0x9e, 0xef,
                ],
                1037,
                [
                    0x81, 0x7c, 0x1a, 0xd4, 0x4f, 0x53, 0x89, 0x0d, 0x97, 0xd0, 0x54, 0x74, 0x64,
                    0x3a, 0xfc, 0x36, 0xd6, 0x0d, 0x1a, 0x8c, 0xe5, 0x56, 0x15, 0x83, 0xf8, 0xd3,
                    0x71, 0x36, 0xcb, 0x6e, 0x9d, 0xcb,
                ],
                (41, 92, 16, 0, 0),
                &NATIVE_6BF1,
            ),
            GeometryProgram::GsE075 => (
                776,
                0xb9c / 4,
                0x268,
                [
                    0xeb, 0x67, 0x7f, 0xe7, 0x0f, 0x77, 0x50, 0x0c, 0xcf, 0x41, 0x89, 0x06, 0x39,
                    0x23, 0xc1, 0x2b, 0x05, 0xe2, 0xab, 0x95, 0xd4, 0x6d, 0xd7, 0x8d, 0x3f, 0xc4,
                    0x12, 0x9f, 0x76, 0x5f, 0x1a, 0x9e,
                ],
                1015,
                [
                    0xdd, 0x22, 0x08, 0x28, 0x75, 0xa5, 0x0b, 0xa8, 0x29, 0xb7, 0xe7, 0xf9, 0x81,
                    0xd5, 0x8c, 0x7b, 0x61, 0xdd, 0x43, 0x64, 0xfe, 0xab, 0xef, 0xa0, 0x2e, 0x68,
                    0x97, 0x56, 0x8f, 0xb1, 0xd5, 0xa0,
                ],
                (44, 94, 17, 0, 0),
                &NATIVE_E075,
            ),
            GeometryProgram::Gs342b => (
                1116,
                0x10e8 / 4,
                0x3bb,
                [
                    0x6d, 0x88, 0x37, 0x78, 0x0b, 0x16, 0xed, 0x9a, 0xbd, 0x55, 0x8d, 0xdf, 0x07,
                    0x89, 0x9e, 0x1c, 0xf8, 0xcc, 0xcc, 0x3e, 0xc7, 0xac, 0x95, 0xda, 0xd0, 0xe2,
                    0xd7, 0x2f, 0x1e, 0x3e, 0xf4, 0x12,
                ],
                1418,
                [
                    0x32, 0x11, 0x59, 0xe6, 0x79, 0xfc, 0xfb, 0x34, 0x34, 0xbe, 0x8f, 0x47, 0x23,
                    0x2d, 0xe7, 0x6c, 0x17, 0x0d, 0xdb, 0x22, 0x25, 0xc5, 0x96, 0xae, 0xa2, 0x04,
                    0x03, 0x3b, 0xfb, 0x93, 0x3e, 0x39,
                ],
                (50, 108, 45, 0, 0),
                &NATIVE_342B,
            ),
            GeometryProgram::Gs7Aae => (
                1464,
                0x165c / 4,
                0x518,
                [
                    0xf7, 0xf3, 0x5a, 0x00, 0x92, 0x1b, 0x97, 0xcf, 0xaa, 0x74, 0x22, 0xa1, 0x08,
                    0x9f, 0xe3, 0x7b, 0x37, 0x3c, 0xb6, 0x4e, 0xfc, 0x56, 0x3f, 0xe2, 0x55, 0x62,
                    0x7e, 0x1f, 0x58, 0x20, 0xa4, 0x1c,
                ],
                1831,
                [
                    0x0b, 0x2c, 0xc4, 0x95, 0xf0, 0xd8, 0x57, 0xb3, 0x5b, 0x8a, 0xb1, 0x65, 0xd0,
                    0xad, 0x8b, 0x10, 0x9a, 0x7d, 0xda, 0xd1, 0x34, 0x5c, 0x5f, 0x95, 0xc5, 0xa3,
                    0x79, 0x1b, 0xa6, 0x4c, 0x7f, 0x5e,
                ],
                (69, 147, 55, 0, 0),
                &NATIVE_7AAE,
            ),
            GeometryProgram::Gs3Ff2 => (
                948,
                0xe4c / 4,
                0x314,
                [
                    0xda, 0xa6, 0x8f, 0xad, 0xd3, 0xf0, 0xb7, 0xad, 0xd8, 0x03, 0xda, 0x93, 0x6c,
                    0x2d, 0x96, 0xf4, 0x16, 0xe6, 0xca, 0x01, 0xd6, 0xcc, 0xaf, 0x13, 0xb4, 0x43,
                    0xe3, 0xf5, 0x86, 0x3a, 0xa5, 0x2f,
                ],
                1187,
                [
                    0x55, 0x6c, 0xc4, 0xd2, 0x45, 0x73, 0xee, 0x57, 0x32, 0x92, 0x59, 0xf3, 0xa0,
                    0x67, 0x8b, 0x5d, 0xc5, 0x58, 0xdf, 0xaf, 0xaa, 0x64, 0x50, 0xe1, 0x95, 0x37,
                    0x5c, 0xdb, 0x35, 0x7e, 0xd0, 0x17,
                ],
                (45, 95, 39, 0, 0),
                &NATIVE_3FF2,
            ),
            GeometryProgram::Gs74df => (
                956,
                0xe70 / 4,
                0x295,
                [
                    0xc4, 0xd5, 0x76, 0xcc, 0x1d, 0xa7, 0x68, 0x04, 0x89, 0xf6, 0x21, 0x1c, 0xfb,
                    0x98, 0x7d, 0x82, 0x1c, 0xbc, 0x1b, 0x0c, 0x0f, 0x78, 0x2b, 0xfe, 0x64, 0x5c,
                    0x21, 0xa8, 0xd8, 0x1e, 0x7b, 0x1c,
                ],
                1196,
                [
                    0xd9, 0x59, 0x33, 0x0a, 0x20, 0x33, 0xed, 0x8c, 0x6f, 0x0b, 0x3e, 0xcf, 0xfa,
                    0x80, 0x67, 0x25, 0x11, 0xe3, 0x22, 0xa6, 0x43, 0x11, 0xbf, 0x5d, 0xa7, 0x28,
                    0x38, 0x91, 0xb1, 0xbe, 0xbd, 0x02,
                ],
                (56, 92, 20, 0, 0),
                &NATIVE_74DF,
            ),
            GeometryProgram::Gs93f3 => (
                964,
                0xe88 / 4,
                0x29b,
                [
                    0xd6, 0x07, 0xa1, 0x29, 0xdb, 0x86, 0x6e, 0x36, 0xfd, 0x19, 0x6c, 0x64, 0x63,
                    0x1a, 0x03, 0x45, 0x77, 0x81, 0xdc, 0x43, 0x9b, 0x9f, 0xef, 0xac, 0x32, 0xaf,
                    0x3d, 0x91, 0x9d, 0x1b, 0x68, 0x35,
                ],
                1202,
                [
                    0xa9, 0xd3, 0x0d, 0x48, 0x80, 0xb5, 0x7a, 0x23, 0x90, 0x65, 0x14, 0x30, 0xef,
                    0xbc, 0x07, 0x08, 0x87, 0xa1, 0xe5, 0x16, 0xa8, 0xa4, 0xa1, 0xb6, 0x5f, 0x06,
                    0x30, 0xd8, 0xcf, 0x18, 0xec, 0xaa,
                ],
                (57, 94, 20, 0, 0),
                &NATIVE_93F3,
            ),
            GeometryProgram::GsF7ca => (
                996,
                0xf10 / 4,
                0x2bd,
                [
                    0x0a, 0x3b, 0xbb, 0x33, 0xaa, 0x0d, 0x3b, 0xa1, 0xce, 0xe3, 0x50, 0x5a, 0xfb,
                    0x6e, 0x8f, 0xf2, 0x1e, 0xe4, 0xfd, 0xc8, 0x60, 0x63, 0x0e, 0xd7, 0xcb, 0xb3,
                    0x6f, 0xa2, 0x29, 0x59, 0x24, 0xe7,
                ],
                1236,
                [
                    0x53, 0x09, 0x6f, 0xe0, 0x51, 0xd1, 0x82, 0xbb, 0xa2, 0xae, 0xdf, 0xa5, 0xb5,
                    0xce, 0x3e, 0xfc, 0x9c, 0xd5, 0xb7, 0xc5, 0xe9, 0x3d, 0xf5, 0xe9, 0xe6, 0x54,
                    0xb8, 0x89, 0x2e, 0x10, 0xc8, 0xfc,
                ],
                (57, 94, 22, 0, 0),
                &NATIVE_F7CA,
            ),
            GeometryProgram::Gs9302 => (
                1260,
                0x1330 / 4,
                0x3f9,
                [
                    0xea, 0x54, 0xee, 0xd1, 0x7a, 0x23, 0x59, 0xf4, 0x43, 0xad, 0xbf, 0xc1, 0x32,
                    0x83, 0xdd, 0x64, 0xb7, 0x2a, 0x88, 0x52, 0x47, 0x0a, 0x35, 0x22, 0x61, 0x37,
                    0x24, 0x3f, 0x37, 0x2c, 0xa0, 0xab,
                ],
                1820,
                [
                    0xc8, 0x46, 0x64, 0xf0, 0x00, 0xbd, 0xdb, 0x22, 0x09, 0xc8, 0xe2, 0xd7, 0xac,
                    0xf6, 0x86, 0x67, 0x0a, 0xb0, 0x1b, 0x7d, 0x03, 0xc4, 0x19, 0x93, 0x79, 0xda,
                    0x0c, 0x1c, 0x0e, 0x8b, 0xbb, 0xc0,
                ],
                (77, 186, 29, 0, 0),
                &NATIVE_9302,
            ),
            GeometryProgram::Gs7F03 => (
                1332,
                0x1444 / 4,
                0x43c,
                [
                    0x2e, 0xba, 0x7e, 0x1f, 0x6a, 0x17, 0x59, 0xf2, 0x2e, 0xf2, 0x10, 0x96, 0xd5,
                    0xe7, 0x72, 0x17, 0x9c, 0x87, 0xd6, 0xd1, 0xeb, 0x0d, 0xd7, 0x1f, 0x34, 0x07,
                    0xbe, 0xe2, 0x2b, 0xd1, 0x80, 0x94,
                ],
                1953,
                [
                    0xd5, 0x6e, 0xb6, 0x97, 0x33, 0xbf, 0xce, 0x42, 0x6c, 0xbe, 0x0b, 0x28, 0x8d,
                    0x3b, 0xa3, 0x3a, 0x5a, 0x8f, 0x0e, 0x98, 0x0a, 0xae, 0x75, 0xbd, 0x2b, 0x63,
                    0xb2, 0x89, 0xa5, 0x7f, 0xb7, 0xd4,
                ],
                (113, 221, 30, 0, 0),
                &NATIVE_7F03,
            ),
            GeometryProgram::Gs8661 => (
                1076,
                0x104c / 4,
                0x30d,
                [
                    0x55, 0xee, 0xe1, 0x97, 0x3f, 0x3d, 0xb6, 0xbc, 0xef, 0x94, 0x72, 0x1e, 0xed,
                    0x5e, 0xe9, 0xa2, 0x71, 0x59, 0x22, 0xc4, 0x56, 0x97, 0xa7, 0x62, 0xc1, 0x1a,
                    0x2f, 0xb0, 0xdb, 0x2b, 0x81, 0x2e,
                ],
                1379,
                [
                    0xfb, 0x4c, 0xab, 0xcf, 0xc3, 0x9c, 0x0a, 0x33, 0x8e, 0x35, 0x48, 0x51, 0xbe,
                    0x87, 0x51, 0x46, 0x0c, 0xa3, 0x1b, 0x09, 0xbb, 0xe5, 0x94, 0xad, 0x16, 0x89,
                    0x09, 0xfb, 0xc8, 0x96, 0x75, 0xb5,
                ],
                (90, 116, 25, 0, 0),
                &NATIVE_8661,
            ),
            GeometryProgram::Gs6Dce => (
                1300,
                0x13c4 / 4,
                0x41e,
                [
                    0x51, 0x5d, 0x00, 0x76, 0x3a, 0xc9, 0x2b, 0x88, 0xb9, 0xd9, 0x5d, 0xe2, 0x5c,
                    0xa2, 0x61, 0xb8, 0xcf, 0x38, 0xf5, 0xe8, 0x30, 0xef, 0xb2, 0xb9, 0xfd, 0x4b,
                    0xac, 0x83, 0xd1, 0x7c, 0xcc, 0xab,
                ],
                1857,
                [
                    0xc3, 0x93, 0x34, 0x6c, 0x9e, 0x58, 0xe3, 0x3d, 0x41, 0x04, 0xba, 0x91, 0x0e,
                    0x3a, 0x66, 0x4c, 0x5e, 0x8f, 0x26, 0xb2, 0x16, 0x54, 0x52, 0x35, 0x60, 0xc6,
                    0x53, 0xf1, 0x39, 0xfe, 0xc3, 0x77,
                ],
                (83, 190, 32, 0, 0),
                &NATIVE_6DCE,
            ),
            GeometryProgram::GsA57e => (
                1028,
                0xf8c / 4,
                0x2dc,
                [
                    0xe5, 0x6b, 0x25, 0xa8, 0x51, 0xa2, 0x3a, 0xa0, 0x37, 0xfe, 0xb5, 0xa6, 0x3d,
                    0xad, 0x0b, 0xb2, 0x07, 0xff, 0x7c, 0xe9, 0x7a, 0x04, 0xca, 0xb7, 0xd2, 0x8d,
                    0xa2, 0x37, 0xb1, 0x63, 0xb9, 0xb2,
                ],
                1267,
                [
                    0xe4, 0x20, 0x73, 0x55, 0x96, 0xc4, 0xf3, 0xb3, 0xdc, 0xff, 0xd4, 0x01, 0x41,
                    0x3c, 0x7d, 0xc1, 0x98, 0x61, 0x07, 0x79, 0x10, 0xa6, 0x14, 0xca, 0xcb, 0x92,
                    0x4b, 0xb6, 0x57, 0x6f, 0x21, 0x80,
                ],
                (65, 98, 25, 0, 0),
                &NATIVE_A57E,
            ),
            GeometryProgram::GsBb19 => (
                1148,
                0x1170 / 4,
                0x3dd,
                [
                    0xf9, 0x05, 0x2c, 0x89, 0x74, 0xa9, 0x99, 0x36, 0xd1, 0xfe, 0x55, 0x84, 0xa1,
                    0x1f, 0xac, 0x17, 0x30, 0x11, 0x70, 0x65, 0x35, 0xbb, 0xb0, 0x57, 0x7d, 0x25,
                    0xd3, 0x89, 0x92, 0x6e, 0xfd, 0xb4,
                ],
                1452,
                [
                    0x45, 0x1a, 0x5e, 0x56, 0xa3, 0xa7, 0x41, 0x24, 0xb3, 0x35, 0x73, 0x90, 0x88,
                    0xc4, 0xf1, 0x10, 0xba, 0xd8, 0x2f, 0x03, 0x65, 0xc4, 0x37, 0x83, 0xe9, 0xec,
                    0x7c, 0x28, 0x83, 0x18, 0xfb, 0xbd,
                ],
                (50, 103, 51, 0, 0),
                &NATIVE_BB19,
            ),
            GeometryProgram::Gs5A3d => (
                1528,
                0x175c / 4,
                0x558,
                [
                    0xb2, 0x73, 0xab, 0x2f, 0x92, 0xe8, 0xa3, 0x4b, 0xad, 0x69, 0x5f, 0x4a, 0x20,
                    0x3a, 0x04, 0x66, 0xa7, 0xd3, 0xa6, 0x1c, 0xef, 0x74, 0xba, 0xb7, 0x06, 0xf4,
                    0xc1, 0x2a, 0xc3, 0x69, 0xe5, 0x6a,
                ],
                1959,
                [
                    0xe9, 0x27, 0xf1, 0x7d, 0x10, 0x6a, 0x91, 0x69, 0x5b, 0xce, 0x74, 0x08, 0x1e,
                    0x4c, 0xbf, 0x42, 0xf4, 0x70, 0x19, 0xa9, 0xd3, 0x79, 0x38, 0x63, 0xe8, 0x4f,
                    0x35, 0x15, 0x7d, 0xe9, 0x18, 0x17,
                ],
                (73, 166, 55, 0, 0),
                &NATIVE_5A3D,
            ),
        };
    if !matches_shader(text, words, original_sha) {
        return Err("world geometry shader differs from the verified program".into());
    }
    cache
        .get_or_init(|| {
            let prefix = &text[..retail];
            let (instructions, decode_error) = isa::decode(prefix);
            if let Some(error) = decode_error {
                return Err(format!("world geometry retail decode failed: {error:?}"));
            }
            if prefix.last() != Some(&0xbf81_0000)
                || prefix[debug_branch] != (0xbf97_0000 | debug_delta as u32)
                || debug_branch + 1 + debug_delta != retail
                || !instructions.iter().any(|(offset, inst)| {
                    *offset == debug_branch && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("world geometry debugger boundary differs".into());
            }
            for &(offset, ref inst) in &instructions {
                if offset == debug_branch {
                    continue;
                }
                match (inst.format, inst.op) {
                    (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09) => {
                        let target = (offset as isize + 1) + prefix[offset] as i16 as isize;
                        if target <= offset as isize
                            || instructions
                                .binary_search_by_key(&(target as usize), |(at, _)| *at)
                                .is_err()
                        {
                            return Err(
                                "world geometry branch escapes its retail instructions".into()
                            );
                        }
                    }
                    (Format::Sopp, 0x01) if offset + 1 == retail => {}
                    (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
                    (Format::Sopp, _)
                    | (Format::Sop1, 0x1f..=0x22)
                    | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                        return Err("world geometry has unexpected retail control flow".into());
                    }
                    _ => {}
                }
            }
            // CDBG_SYS alone enters the system debugger path. The retail prefix
            // retains all ordinary shader operations and never calls the tail.
            let mut retail = prefix.to_vec();
            retail[debug_branch] = 0xbf80_0000;
            let lowered = if program == GeometryProgram::Gs9302 {
                rdna2::lower_gs9302(&retail)?
            } else {
                let lowered = rdna2::lower(&retail)?;
                rdna2::verify(&retail, &lowered)?;
                lowered
            };
            if (
                lowered.vgprs,
                lowered.mads,
                lowered.branches,
                lowered.pc_relocs,
                lowered.image_sample_adjustments,
            ) != stats
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, lowered_words, lowered_sha)
            {
                return Err("world native geometry differs from verified retail lowering".into());
            }
            Ok(lowered.code)
        })
        .clone()
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn range(base: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes).filter(|&end| end <= LIMIT);
    match end {
        Some(end) if base >= 4096 && bytes != 0 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err(format!("invalid world geometry range {base:#x}+{bytes:#x}")),
    }
}

fn at(base: u64, offset: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if !(4096..LIMIT).contains(&base) {
        return Err("invalid world geometry root".into());
    }
    range(
        base.checked_add(offset)
            .ok_or("world geometry offset overflow")?,
        bytes,
        alignment,
    )
}

struct Reader<F> {
    read: F,
    inputs: Vec<GeometryInput>,
    captured: usize,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reader<F> {
    fn capture(&mut self, range: Range<u64>, role: &str) -> Result<GeometryInput, String> {
        let size = (range.end - range.start) as usize;
        self.captured = self
            .captured
            .checked_add(size)
            .filter(|&sum| sum <= MAX_CAPTURE_BYTES)
            .ok_or("world geometry exceeds the input byte budget")?;
        let mut bytes = vec![0; size];
        (self.read)(range.start, &mut bytes)
            .map_err(|err| format!("world geometry {role} {range:#x?}: {err}"))?;
        for previous in &self.inputs {
            let lo = range.start.max(previous.guest_va);
            let hi = range
                .end
                .min(previous.guest_va + previous.bytes.len() as u64);
            if lo < hi
                && bytes[(lo - range.start) as usize..(hi - range.start) as usize]
                    != previous.bytes
                        [(lo - previous.guest_va) as usize..(hi - previous.guest_va) as usize]
            {
                return Err(format!(
                    "world geometry {role} disagrees with captured input bytes"
                ));
            }
        }
        Ok(GeometryInput {
            guest_va: range.start,
            bytes,
        })
    }

    fn input(&mut self, range: Range<u64>, role: &str) -> Result<&[u8], String> {
        let captured = self.capture(range, role)?;
        self.inputs.push(captured);
        Ok(&self.inputs.last().unwrap().bytes)
    }

    fn descriptor(
        &mut self,
        root: u64,
        offset: u64,
        stride: u32,
        flags: u32,
        role: &str,
    ) -> Result<View, String> {
        View::checked(
            words(self.input(at(root, offset, 16, 4)?, role)?),
            stride,
            flags,
            role,
        )
    }
}

struct View {
    extent: Range<u64>,
    stride: u32,
    count: u32,
}

impl View {
    fn checked(raw: [u32; 4], stride: u32, flags: u32, role: &str) -> Result<Self, String> {
        let [lo, high_stride, count, controls] = raw;
        if high_stride >> 16 != stride || controls != flags {
            return Err(format!(
                "world geometry {role} V# does not match its verified layout"
            ));
        }
        let base = address([lo, high_stride & 0xffff]);
        Ok(Self {
            extent: range(base, u64::from(stride) * u64::from(count), 4)?,
            stride,
            count,
        })
    }

    fn window(&self, offset: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > u64::from(u32::MAX) + 1)
        {
            return Err("world geometry descriptor byte offset exceeds the shader domain".into());
        }
        let span = at(self.extent.start, offset, bytes, alignment)?;
        if span.end > self.extent.end {
            return Err(format!(
                "world geometry shader window {span:#x?} exceeds its V#"
            ));
        }
        Ok(span)
    }

    fn record(&self, index: u32, bytes: u64) -> Result<Range<u64>, String> {
        if index >= self.count || bytes > u64::from(self.stride) {
            return Err("world geometry shader record exceeds its V#".into());
        }
        self.window(u64::from(index) * u64::from(self.stride), bytes, 4)
    }
}

fn checked_list<'a, F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &'a mut Reader<F>,
    global: u64,
    selector: u32,
    count: u32,
    published: Range<u64>,
    select_row: Option<&mut PaletteRowSelector<'_>>,
) -> Result<&'a [u8], String> {
    if select_row.is_none() && selector & 0xf800_0000 != 0x1000_0000 {
        return Err("world geometry requires the indirect U32 list mode".into());
    }
    let table = memory.descriptor(global, 0x20, 16, RECORDS, "list table")?;
    if table.count != 196608 {
        return Err("world geometry list table has an unverified capacity".into());
    }
    let slot = match select_row {
        Some(select) => select(selector, WorldPaletteRow::List, table.count)?,
        None => selector & 0x3ff,
    };
    let raw = words(memory.input(table.record(slot, 16)?, "selected list descriptor")?);
    let view = View::checked(raw, 4, LIST_RECORDS, "ordered list")?;
    let bytes = u64::from(count) * 4;
    let first = u64::from((selector >> 10) & 0x1ffff) * 16;
    let selected = view.window(first * 4, bytes, 4)?;
    if view.count != 524288
        || view.extent.start != published.start
        || selected.end > published.end
        || published.end > view.extent.end
        || !published.end.is_multiple_of(4)
    {
        return Err("world geometry selected list exceeds the retired producer extent".into());
    }
    memory.input(selected, "retired B266 list")
}

fn cluster_ids(ordered: &[u8]) -> BTreeSet<u32> {
    ordered
        .chunks_exact(4)
        .map(|entry| words::<1>(entry)[0] & 0xffff)
        .collect()
}

fn checked_clusters<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &mut Reader<F>,
    global: u64,
    selector: u32,
    count: u32,
    published: Range<u64>,
) -> Result<BTreeSet<u32>, String> {
    Ok(cluster_ids(checked_list(
        memory, global, selector, count, published, None,
    )?))
}

fn checked_vertices<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &mut Reader<F>,
    mesh: &View,
    clusters: BTreeSet<u32>,
) -> Result<BTreeSet<u16>, String> {
    let [header, triangle_capacity] = words(memory.input(mesh.window(0, 8, 4)?, "mesh header")?);
    let cluster_count = header & 0x1ffff;
    let payload = 12 + u64::from(cluster_count) * 16;
    let mut vertices = BTreeSet::new();
    for id in clusters {
        if id >= cluster_count {
            return Err(format!(
                "world geometry ordered cluster {id} exceeds count {cluster_count}"
            ));
        }
        let [counts, offsets] = words(memory.input(
            mesh.window(12 + u64::from(id) * 16, 8, 4)?,
            "selected cluster header",
        )?);
        let triangles = 1 + ((counts >> 7) & 127);
        let vertex_count = 1 + (counts & 127);
        let first_triangle = (offsets >> 16) | ((counts << 1) & 0x10000);
        let first_vertex = (offsets & 0xffff) | ((counts << 2) & 0x10000);
        if first_triangle + triangles > triangle_capacity {
            return Err("world geometry triangles exceed the checked primitive payload".into());
        }
        let primitives = mesh.window(
            payload + u64::from(first_triangle) * 4,
            u64::from(triangles) * 4,
            4,
        )?;
        let data = memory.input(primitives, "selected cluster triangles")?;
        for triangle in data.chunks_exact(4).map(|data| words::<1>(data)[0]) {
            if [0, 7, 14]
                .into_iter()
                .any(|shift| (triangle >> shift) & 127 >= vertex_count)
            {
                return Err(
                    "world geometry primitive refers to an unallocated cluster vertex".into(),
                );
            }
        }
        let start = payload + u64::from(triangle_capacity) * 4 + u64::from(first_vertex) * 2;
        let end = start + u64::from(vertex_count) * 2;
        if end > 0x8000_0000 {
            return Err("world geometry vertex indices exceed the shader's 31-bit offset".into());
        }
        let aligned = start & !3;
        let data = memory.input(
            mesh.window(aligned, end.next_multiple_of(4) - aligned, 4)?,
            "selected cluster vertices",
        )?;
        vertices.extend(
            data[(start - aligned) as usize..(end - aligned) as usize]
                .chunks_exact(2)
                .map(|entry| u16::from_le_bytes(entry.try_into().unwrap())),
        );
    }
    Ok(vertices)
}

fn packed_stream(word: u32, vertex: u16, width: usize, bytes: &[u8]) -> Result<&[u8], String> {
    let stride = (word >> 3) & 60;
    let start = ((word >> 7) & !3) + u32::from(vertex) * stride;
    if stride == 0 {
        return Err("world geometry packed stream has an invalid stride".into());
    }
    let start = start as usize;
    bytes
        .get(start..start + width)
        .ok_or_else(|| format!("world geometry packed vertex {vertex} exceeds its stream"))
}

fn finite(data: &[u8]) -> bool {
    data.chunks_exact(4)
        .all(|word| f32::from_bits(words::<1>(word)[0]).is_finite())
}

fn check_image_texels(
    packed: &[u8],
    vertices: &BTreeSet<u16>,
    view: TSharp,
    selector: f32,
) -> Result<(), String> {
    let header = words::<32>(packed);
    let attribute = header[1];
    if attribute & 15 != 6
        || !selector.is_finite()
        || !(0.0..65536.0).contains(&selector)
        || header[27] > 2
        || ![24, 25, 26, 28, 29, 30]
            .into_iter()
            .all(|i| f32::from_bits(header[i]).is_finite())
        || (header[3] & 15 != 2 && !f32::from_bits(header[31]).is_finite())
    {
        return Err("world geometry packed attribute or quantization control differs from the verified shape".into());
    }
    let width = view.width();
    let fragment = width & 7;
    let rows = width >> (8 - fragment);
    if rows == 0 {
        return Err("world geometry material atlas has no selectable rows".into());
    }
    let row_base = (256 >> fragment) * (selector as u32).min(rows - 1);
    let uv_width = if header[3] & 15 == 2 { 8 } else { 4 };
    for &vertex in vertices {
        for (slot, width) in [(0, 8), (2, 4), (3, uv_width)] {
            packed_stream(header[slot], vertex, width, packed)?;
        }
        // The RGBA8 UNORM blue channel is converted back to its byte by
        // multiply by 255, add 0.5 and unsigned truncation.
        let blue = packed_stream(attribute, vertex, 4, packed)?[2];
        if row_base + u32::from(blue) >= width {
            return Err("world geometry material sample leaves its checked 1D image".into());
        }
    }
    Ok(())
}

/// The caller supplies retired draw arguments, the corresponding completed
/// B266 list extent, and immutable ordered bytes for every requested window.
pub(super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<GeometryPlan, String> {
    validate_geometry_impl(
        text,
        user,
        expected_args,
        published_list,
        read,
        GeometryProgram::Gs8541,
        None,
    )
    .map(|(plan, _)| plan)
}

struct NativeChecks<'a> {
    mesh: &'a mut OrderedMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
}

pub(super) fn validate_geometry_with_native_checks<'a>(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mesh: &'a mut OrderedMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
) -> Result<GeometryPlan, String> {
    validate_geometry_impl(
        text,
        user,
        expected_args,
        published_list,
        read,
        GeometryProgram::Gs8541,
        Some(NativeChecks { mesh, row }),
    )
    .map(|(plan, _)| plan)
}

/// Stages one original GS3E75 B266 point with the shared GPU resource checks.
pub(super) fn validate_geometry_3e75<'a>(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mesh: &'a mut OrderedMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
) -> Result<GeometryPlan, String> {
    if expected_args != [1, 1, 0, 0] || user[10] & 0xf800_0000 != 0x1000_0000 {
        return Err("GS3E75 requires its measured one-point ordered B266 geometry".into());
    }
    validate_geometry_impl(
        text,
        user,
        expected_args,
        published_list,
        read,
        GeometryProgram::Gs3E75,
        Some(NativeChecks { mesh, row }),
    )
    .map(|(plan, _)| plan)
}

/// Stages the authenticated E075 draw's own ordered fixed transforms, mesh,
/// scene inputs and atlas. The GPU callbacks check reached rows and vertex reads.
pub(super) fn validate_geometry_e075<'a>(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mesh: &'a mut OrderedMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
) -> Result<GeometryPlan, String> {
    if expected_args != [1, 1, 0, 0]
        || user[10] & 0xf800_0000 != 0x1000_0000
        || u64::from(user[9] >> 12) << 4 != 0x460
    {
        return Err("GS E075 requires its measured one-point ordered B266 geometry".into());
    }
    validate_geometry_impl(
        text,
        user,
        expected_args,
        published_list,
        read,
        GeometryProgram::GsE075,
        Some(NativeChecks { mesh, row }),
    )
    .map(|(plan, _)| plan)
}

/// Validates GS6BF1 and retains the secondary image when its native branch is active.
pub(super) fn validate_geometry_6bf1_with_native_checks<'a>(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mesh: &'a mut OrderedMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
) -> Result<(GeometryPlan, Option<PixelTexture>), String> {
    validate_geometry_impl(
        text,
        user,
        expected_args,
        published_list,
        read,
        GeometryProgram::Gs6Bf1,
        Some(NativeChecks { mesh, row }),
    )
}

#[allow(clippy::too_many_arguments)]
fn capture_secondary_texture(
    memory: &mut Reader<impl FnMut(u64, &mut [u8]) -> Result<(), String>>,
    scene: u64,
    global: u64,
    entities: &View,
    entity: u32,
    materials: &View,
    material_offset: u32,
    textures: &View,
    select: &mut PaletteRowSelector<'_>,
) -> Result<Option<PixelTexture>, String> {
    let view = memory.descriptor(scene, 0x40, 8, RECORDS, "GS6BF1 secondary control table")?;
    if view.count != SECONDARY_SELECTOR_RECORDS {
        return Err("GS6BF1 secondary control table has an unverified capacity".into());
    }
    let entity_record = entities.record(entity, 48)?;
    let [index] = words(memory.input(
        at(entity_record.start, 0x2c, 4, 4)?,
        "GS6BF1 entity secondary control index",
    )?);
    let row = select(index, WorldPaletteRow::SecondaryTextureRow, view.count)?;
    let [flag] = words(memory.input(view.record(row, 4)?, "GS6BF1 secondary texture selector")?);
    match select(flag, WorldPaletteRow::SecondaryTextureEnabled, 2)? {
        0 => return Ok(None),
        1 => {}
        _ => return Err("GS6BF1 secondary texture selector returned an invalid flag".into()),
    }

    let samplers = memory.descriptor(global, 0, 16, RECORDS, "GS6BF1 sampler table")?;
    let sampler = memory.input(samplers.record(0x41, 16)?, "GS6BF1 secondary sampler")?;
    if words::<4>(sampler) != [0x92, 0x00ff_f000, 0x0650_0000, 0] {
        return Err("GS6BF1 secondary sampler differs from the verified controls".into());
    }
    let offset = material_offset
        .checked_add(0xc)
        .ok_or("GS6BF1 secondary material offset wraps in the shader")?;
    let [slot] = words(memory.input(
        materials.window(u64::from(offset), 4, 4)?,
        "GS6BF1 secondary T# slot",
    )?);
    let slot = select(slot, WorldPaletteRow::Material, textures.count)?;
    let span = textures.record(slot, 32)?;
    let descriptor_va = span.start;
    let descriptor = words(memory.input(span, "GS6BF1 secondary T#")?);
    let image = TSharp(descriptor);
    // Measured BC1 sRGB 4x4 base mip in the S_4KB layout.
    if descriptor[1] & !0xff != 0xcaa0_0000
        || descriptor[2..] != [0x0000_c000, 0x9050_0fac, 0, 0x0070_0000, 0, 0]
        || image.is_null()
    {
        return Err("GS6BF1 secondary image differs from the verified BC1 sRGB layout".into());
    }
    let guest_base = image.base_field();
    let source = memory.capture(range(guest_base, 4096, 4096)?, "GS6BF1 secondary image")?;
    Ok(Some(PixelTexture {
        descriptor_va,
        guest_base,
        descriptor,
        bytes: source.bytes,
    }))
}

fn validate_geometry_impl(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    program: GeometryProgram,
    mut checks: Option<NativeChecks<'_>>,
) -> Result<(GeometryPlan, Option<PixelTexture>), String> {
    let max_points = if program == GeometryProgram::Gs8541 && checks.is_some() {
        GS8541_MAX_ORDERED_POINTS
    } else {
        MAX_POINTS
    };
    let [points, 1, 0, 0] = expected_args else {
        return Err("world geometry requires one bounded ordered point list".into());
    };
    if !(1..=max_points).contains(&points) {
        return Err("world geometry requires one bounded ordered point list".into());
    }
    let code = lower(text, program)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let draw = address([user[6], user[7]]);
    // The submitted draw uses the original sequence of full U32 list entries.
    let ordered = checked_list(
        &mut memory,
        global,
        user[10],
        points,
        published_list,
        checks.as_mut().map(|checks| &mut *checks.row),
    )?
    .to_vec();
    let mesh = memory.descriptor(local, 0x20, 1, RAW, "mesh")?;
    if program == GeometryProgram::GsE075 && mesh.count != 0xa0 {
        return Err("GS E075 mesh extent differs from the captured layout".into());
    }
    let vertices = if checks.is_none() {
        Some(checked_vertices(&mut memory, &mesh, cluster_ids(&ordered))?)
    } else {
        None
    };
    let draws_scalars = address(words(
        memory.input(range(draw, 8, 8)?, "draw scalar pointer")?,
    ));
    let [fallback, _, uv_mode] =
        words(memory.input(range(draws_scalars, 12, 4)?, "draw selectors")?).map(f32::from_bits);
    let model = memory.descriptor(local, 0x40, 1, RAW, "model matrices")?;
    let scale = memory.descriptor(local, 0x30, 1, RAW, "scale scalars")?;
    let frame = address(words(
        memory.input(at(local, 0x50, 8, 8)?, "frame pointer")?,
    ));
    if !finite(memory.input(
        model.window(0, 128, 4)?,
        "current and previous model matrices",
    )?) || !finite(memory.input(scale.window(0x44, 8, 4)?, "scale constants")?)
        || !finite(memory.input(
            at(frame, 0x160, 128, 4)?,
            "current and previous frame matrices",
        )?)
    {
        return Err("world geometry transform contains a nonfinite value".into());
    }

    let object = memory.descriptor(local, 0x10, 1, RAW, "entity selector")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "entity records")?;
    let mut entity = words::<1>(memory.input(object.window(0x14, 4, 4)?, "entity row index")?)[0];
    if let Some(checks) = &mut checks {
        entity = (checks.row)(entity, WorldPaletteRow::Entity, entities.count)?;
    }
    let [entity_flags, uv_row] =
        words(memory.input(entities.record(entity, 8)?, "selected entity record")?);
    let fallback_view = memory.descriptor(scene, 0x490, 8, RECORDS, "fallback table")?;
    let fallback_index = match &mut checks {
        Some(checks) => (checks.row)(entity_flags, WorldPaletteRow::Fallback, fallback_view.count)?,
        None => entity_flags & 0xffff,
    };
    let fallback_bits = words::<1>(memory.input(
        fallback_view.record(fallback_index, 4)?,
        "selected fallback scalar",
    )?)[0];
    let fallback_row = f32::from_bits(fallback_bits);
    if !fallback_row.is_finite() || !uv_mode.is_finite() || uv_mode >= 4.0 {
        return Err("world geometry entity or UV selector has undefined conversion".into());
    }
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "UV coefficients")?;
    let uv_selection = match &mut checks {
        Some(checks) => {
            let offset = (checks.row)(
                uv_row,
                WorldPaletteRow::Uv {
                    mode_bits: uv_mode.to_bits(),
                },
                uv.count,
            )?;
            (offset != u32::MAX).then_some(u64::from(offset))
        }
        None if uv_mode >= 0.0 => {
            let row = uv.record(uv_row >> 16, 96)?;
            Some(row.start - uv.extent.start + uv_mode as u64 * 12)
        }
        None => None,
    };
    if let Some(offset) = uv_selection {
        if !finite(memory.input(uv.window(offset, 12, 4)?, "current UV selection")?)
            || !finite(memory.input(uv.window(offset + 48, 12, 4)?, "previous UV selection")?)
        {
            return Err("world geometry selected nonfinite UV coefficients".into());
        }
    }

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "material table")?;
    let mut slot = words::<1>(memory.input(
        materials.window(u64::from(user[11]) + 8, 4, 4)?,
        "material image index",
    )?)[0];
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "global texture table")?;
    let secondary = if program == GeometryProgram::Gs6Bf1 {
        let checks = checks
            .as_mut()
            .ok_or("GS6BF1 requires native resource validation")?;
        capture_secondary_texture(
            &mut memory,
            scene,
            global,
            &entities,
            entity,
            &materials,
            user[11],
            &textures,
            checks.row,
        )?
    } else {
        None
    };
    if let Some(checks) = &mut checks {
        slot = (checks.row)(slot, WorldPaletteRow::Material, textures.count)?;
    }
    let descriptor_span = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "material T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("world geometry requires a verified linear RGBA8 sRGB 1D image".into());
    }
    let packed_words = address([user[8], user[9]]);
    let packed_bytes = (packed_words >> 44) << 4;
    let packed_limit = if program == GeometryProgram::Gs8541 {
        GS8541_MAX_PACKED_BYTES
    } else {
        MAX_PACKED_BYTES
    };
    if !(128..=packed_limit).contains(&packed_bytes) {
        return Err("world geometry packed stream exceeds its bounded descriptor".into());
    }
    let packed_va = (packed_words << 4) & (LIMIT - 1);
    let packed = memory.capture(range(packed_va, packed_bytes, 16)?, "packed vertices")?;
    // The alternate 3E75 color fetch reads sixteen bytes and needs a distinct proof.
    // Mode six reads four packed UNORM bytes, sharing the GS8541 accessed footprint.
    if program == GeometryProgram::Gs3E75 && words::<1>(&packed.bytes[4..8])[0] & 15 != 6 {
        return Err("GS3E75 requires its verified packed color format".into());
    }
    if let Some(checks) = checks {
        let selector = (checks.row)(
            fallback_bits,
            WorldPaletteRow::Atlas {
                fallback_bits: fallback.to_bits(),
            },
            image.width(),
        )?;
        memory.inputs.push(packed);
        let mesh = memory.capture(mesh.extent, "complete mesh for native ordered proof")?;
        (checks.mesh)(
            &ordered,
            &mesh.bytes,
            &memory.inputs.last().unwrap().bytes,
            image.width(),
            f32::from_bits(selector),
            secondary.is_some(),
        )?;
        memory.inputs.push(mesh);
    } else {
        check_image_texels(
            &packed.bytes,
            vertices.as_ref().unwrap(),
            image,
            if fallback_row >= 0.0 {
                fallback_row
            } else {
                fallback
            },
        )?;
        memory.inputs.push(packed);
    }

    let format =
        tile::format(image.format()).ok_or("world geometry material format layout missing")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let source = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "material image",
    )?;
    let plan = GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: source.guest_va,
            bytes: source.bytes,
        }),
    };
    Ok((plan, secondary))
}
