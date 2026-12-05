//! Raphael-only state for the 64×32 raster self-test. Derived from a RADV legacy VS/PS
//! triangle trace with RGBA8, no depth, no blend, one sample and a linear target. Preserve
//! the packet order when comparing with the reference. Only BOs owned by the test may
//! supply memory addresses. The register offsets refer to Mesa’s gfx103 register database.

use crate::{amdgpu::Buffer, gfx::LinearRgba8Target, pm4::Stream};

pub(super) fn preamble(stream: &mut Stream, vertex_address: u64) {
    let vs_hi = (vertex_address >> 40) as u32;
    // CONTEXT_CONTROL
    stream.dw.extend([0xc0012800, 0x80000000, 0x80000000]);
    // CLEAR_STATE
    stream.dw.extend([0xc0001200, 0x00000000]);
    // SPI_SHADER_PGM_RSRC3_PS
    stream.set_sh(0x007, &[0x003f0003]);
    // SPI_SHADER_REQ_CTRL_PS
    stream.set_sh(0x030, &[0x00000007]);
    // SPI_SHADER_USER_ACCUM_PS_0, SPI_SHADER_USER_ACCUM_PS_1, SPI_SHADER_USER_ACCUM_PS_2, SPI_SHADER_USER_ACCUM_PS_3
    stream.set_sh(0x032, &[0, 0, 0, 0]);
    // SPI_SHADER_PGM_RSRC4_VS
    stream.set_sh(0x041, &[0x0000ffff]);
    // SPI_SHADER_REQ_CTRL_VS
    stream.set_sh(0x070, &[0]);
    // SPI_SHADER_USER_ACCUM_VS_0, SPI_SHADER_USER_ACCUM_VS_1, SPI_SHADER_USER_ACCUM_VS_2, SPI_SHADER_USER_ACCUM_VS_3
    stream.set_sh(0x072, &[0, 0, 0, 0]);
    // SPI_SHADER_PGM_RSRC4_PS
    stream.set_sh(0x001, &[0]);
    // SPI_SHADER_PGM_RSRC4_HS
    stream.set_sh(0x101, &[0x0000ffff]);
    // SPI_SHADER_USER_ACCUM_ESGS_0, SPI_SHADER_USER_ACCUM_ESGS_1, SPI_SHADER_USER_ACCUM_ESGS_2, SPI_SHADER_USER_ACCUM_ESGS_3
    stream.set_sh(0x0b2, &[0, 0, 0, 0]);
    // SPI_SHADER_PGM_HI_ES
    stream.set_sh(0x0c9, &[vs_hi]);
    // SPI_SHADER_PGM_RSRC3_HS
    stream.set_sh(0x107, &[0xffff003f]);
    // SPI_SHADER_USER_ACCUM_LSHS_0, SPI_SHADER_USER_ACCUM_LSHS_1, SPI_SHADER_USER_ACCUM_LSHS_2, SPI_SHADER_USER_ACCUM_LSHS_3
    stream.set_sh(0x132, &[0, 0, 0, 0]);
    // SPI_SHADER_PGM_HI_LS
    stream.set_sh(0x149, &[vs_hi]);
    // DB_DFSM_CONTROL
    stream.set_context(0x028038, &[0x00000002]);
    // DB_RMI_L2_CACHE_CONTROL, TA_BC_BASE_ADDR, TA_BC_BASE_ADDR_HI
    stream.set_context(0x02807c, &[0x00150055, 0, 0]);
    // CB_RMI_GL2_CACHE_CONTROL
    stream.set_context(0x028410, &[0x00440044]);
    // SX_PS_DOWNCONVERT_CONTROL
    stream.set_context(0x028750, &[0x000000ff]);
    // PA_SU_SMALL_PRIM_FILTER_CNTL
    stream.set_context(0x028830, &[0x00000001]);
    // VGT_HOS_MAX_TESS_LEVEL
    stream.set_context(0x028a18, &[0x42800000]);
    // VGT_ESGS_RING_ITEMSIZE
    stream.set_context(0x028aac, &[0x00000001]);
    // VGT_TESS_DISTRIBUTION
    stream.set_context(0x028b50, &[0xd8181e0c]);
    // PA_SC_BINNER_CNTL_1
    stream.set_context(0x028c48, &[0x03ff0054]);
    // PA_SC_NGG_MODE_CNTL
    stream.set_context(0x028c50, &[0x00000200]);
    // VGT_VERTEX_REUSE_BLOCK_CNTL
    stream.set_context(0x028c58, &[0x0000000e]);
    // GE_MIN_VTX_INDX, GE_INDX_OFFSET
    stream.set_uconfig(0x030924, &[0, 0]);
    // GE_MAX_VTX_INDX, VGT_INSTANCE_BASE_ID
    stream.set_uconfig(0x030964, &[0xffffffff, 0]);
    // GE_STEREO_CNTL
    stream.set_uconfig(0x03097c, &[0]);
    // GE_USER_VGPR_EN
    stream.set_uconfig(0x030988, &[0]);
    // PA_SU_LINE_STIPPLE_VALUE, PA_SC_LINE_STIPPLE_STATE
    stream.set_uconfig(0x030a00, &[0, 0]);
    // SPI_SHADER_PGM_HI_VS
    stream.set_sh(0x049, &[vs_hi]);
    // PA_CL_NGG_CNTL
    stream.set_context(0x028838, &[0x00000078]);
    // PA_CL_VRS_CNTL
    stream.set_context(0x028848, &[0x00000200]);
    // VGT_MULTI_PRIM_IB_RESET_INDX
    stream.set_context(0x02840c, &[0xffffffff]);
    // PA_SU_POINT_SIZE, PA_SU_POINT_MINMAX
    stream.set_context(0x028a00, &[0x00080008, 0xffff0000]);
    // PA_SU_SMALL_PRIM_FILTER_CNTL
    stream.set_context(0x028830, &[0x00000041]);
    // SPI_INTERP_CONTROL_0
    stream.set_context(0x0286d4, &[0x0000086b]);
    // PA_SU_VTX_CNTL
    stream.set_context(0x028be4, &[0x0000002d]);
    // PA_CL_VTE_CNTL
    stream.set_context(0x028818, &[0x0000043f]);
    // PA_SU_LINE_STIPPLE_SCALE
    stream.set_context(0x028828, &[0x3f800000]);
    // CP_COHER_START_DELAY
    stream.set_uconfig(0x0301ec, &[0x00000020]);
    // TA_CS_BC_BASE_ADDR, TA_CS_BC_BASE_ADDR_HI
    stream.set_uconfig(0x030e00, &[0, 0]);
    // COMPUTE_PGM_HI
    stream.set_sh(0x20d, &[0]);
    // COMPUTE_DESTINATION_EN_SE0, COMPUTE_DESTINATION_EN_SE1
    stream.set_sh(0x216, &[0xffffffff, 0]);
    // COMPUTE_DESTINATION_EN_SE2, COMPUTE_DESTINATION_EN_SE3
    stream.set_sh(0x219, &[0, 0]);
    // COMPUTE_USER_ACCUM_0, COMPUTE_USER_ACCUM_1, COMPUTE_USER_ACCUM_2, COMPUTE_USER_ACCUM_3
    stream.set_sh(0x224, &[0, 0, 0, 0]);
    // COMPUTE_DISPATCH_TUNNEL
    stream.set_sh(0x27d, &[0]);
    // COMPUTE_START_X, COMPUTE_START_Y, COMPUTE_START_Z
    stream.set_sh(0x204, &[0, 0, 0]);
}

pub(super) fn draw(
    stream: &mut Stream,
    vertex_address: u64,
    pixel_address: u64,
    layout: &LinearRgba8Target,
    target: &Buffer<'_>,
) -> Result<(), String> {
    let (vs_lo, vs_hi) = ((vertex_address >> 8) as u32, (vertex_address >> 40) as u32);
    let (ps_lo, ps_hi) = ((pixel_address >> 8) as u32, (pixel_address >> 40) as u32);
    // PA_SC_WINDOW_SCISSOR_TL, PA_SC_WINDOW_SCISSOR_BR
    stream.set_context(0x028204, &[0, 0x00200040]);
    // PA_SC_SCREEN_SCISSOR_BR
    stream.set_context(0x028034, &[0x00200040]);
    // CB_DCC_CONTROL
    stream.set_context(0x028424, &[0x00000418]);
    // SX_PS_DOWNCONVERT, SX_BLEND_OPT_EPSILON, SX_BLEND_OPT_CONTROL
    stream.set_context(0x028754, &[0x00000005, 0x00000006, 0]);
    // DB_COUNT_CONTROL
    stream.set_context(0x028004, &[0x00000001]);
    // PA_SC_BINNER_CNTL_0
    stream.set_context(0x028c44, &[0x19fc0120]);
    // SPI_SHADER_PGM_LO_VS, SPI_SHADER_PGM_HI_VS, SPI_SHADER_PGM_RSRC1_VS, SPI_SHADER_PGM_RSRC2_VS
    stream.set_sh(0x048, &[vs_lo, vs_hi, 0x0b2c0001, 0x00000008]);
    // SPI_VS_OUT_CONFIG
    stream.set_context(0x0286c4, &[0]);
    // SPI_SHADER_POS_FORMAT
    stream.set_context(0x02870c, &[0x00000044]);
    // PA_CL_VS_OUT_CNTL
    stream.set_context(0x02881c, &[0x01240000]);
    // SPI_SHADER_PGM_RSRC3_VS
    stream.set_sh_indexed(0x046, 3, 0x003fffff);
    // SPI_SHADER_LATE_ALLOC_VS
    stream.set_sh(0x047, &[0]);
    // GE_PC_ALLOC
    stream.set_uconfig(0x030980, &[0x000007fe]);
    // SPI_SHADER_PGM_LO_PS, SPI_SHADER_PGM_HI_PS, SPI_SHADER_PGM_RSRC1_PS, SPI_SHADER_PGM_RSRC2_PS
    stream.set_sh(0x008, &[ps_lo, ps_hi, 0x022c0001, 0x0000000c]);
    // SPI_PS_INPUT_ENA, SPI_PS_INPUT_ADDR
    stream.set_context(0x0286cc, &[0x00000080, 0x00000080]);
    // PA_SC_SHADER_CONTROL
    stream.set_context(0x028c40, &[0]);
    // SPI_PS_IN_CONTROL
    stream.set_context(0x0286d8, &[0]);
    // VGT_PRIMITIVEID_EN
    stream.set_context(0x028a84, &[0]);
    // VGT_GS_MODE
    stream.set_context(0x028a40, &[0]);
    // VGT_REUSE_OFF
    stream.set_context(0x028ab4, &[0]);
    // VGT_SHADER_STAGES_EN
    stream.set_context(0x028b54, &[0x00010000]);
    // VGT_DRAW_PAYLOAD_CNTL
    stream.set_context(0x028a98, &[0]);
    // DB_VRS_OVERRIDE_CNTL
    stream.set_context(0x028064, &[0x00000051]);
    // CB_SHADER_MASK
    stream.set_context(0x02823c, &[0x0000000f]);
    // SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT
    stream.set_context(0x028710, &[0, 0x00000004]);
    layout.bind(stream, target)?;
    // CB_COLOR1_INFO
    stream.set_context(0x028cac, &[0]);
    // CB_COLOR2_INFO
    stream.set_context(0x028ce8, &[0]);
    // CB_COLOR3_INFO
    stream.set_context(0x028d24, &[0]);
    // CB_COLOR4_INFO
    stream.set_context(0x028d60, &[0]);
    // CB_COLOR5_INFO
    stream.set_context(0x028d9c, &[0]);
    // CB_COLOR6_INFO
    stream.set_context(0x028dd8, &[0]);
    // CB_COLOR7_INFO
    stream.set_context(0x028e14, &[0]);
    // DB_Z_INFO, DB_STENCIL_INFO
    stream.set_context(0x028040, &[0, 0]);
    // DB_RENDER_CONTROL
    stream.set_context(0x028000, &[0]);
    // DB_RENDER_OVERRIDE2
    stream.set_context(0x028010, &[0x08000000]);
    // PA_CL_GB_VERT_CLIP_ADJ, PA_CL_GB_VERT_DISC_ADJ, PA_CL_GB_HORZ_CLIP_ADJ, PA_CL_GB_HORZ_DISC_ADJ
    stream.set_context(0x028be8, &[0x44ffde00, 0x3f800000, 0x447fbe00, 0x3f800000]);
    // DB_SHADER_CONTROL
    stream.set_context(0x02880c, &[0x00000010]);
    // PA_SC_CLIPRECT_RULE
    stream.set_context(0x02820c, &[0x0000ffff]);
    // PA_CL_VPORT_XSCALE, PA_CL_VPORT_XOFFSET, PA_CL_VPORT_YSCALE, PA_CL_VPORT_YOFFSET, PA_CL_VPORT_ZSCALE, PA_CL_VPORT_ZOFFSET
    stream.set_context(
        0x02843c,
        &[
            0x42000000, 0x42000000, 0x41800000, 0x41800000, 0x3f800000, 0,
        ],
    );
    // PA_SC_VPORT_ZMIN_0, PA_SC_VPORT_ZMAX_0
    stream.set_context(0x0282d0, &[0, 0x3f800000]);
    // DB_RENDER_OVERRIDE
    stream.set_context(0x02800c, &[0]);
    // PA_SC_VPORT_SCISSOR_0_TL, PA_SC_VPORT_SCISSOR_0_BR
    stream.set_context(0x028250, &[0x80000000, 0x00200040]);
    // VGT_PRIMITIVE_TYPE
    stream.set_uconfig_indexed(0x030908, 1, 0x00000011);
    // VGT_GS_OUT_PRIM_TYPE
    stream.set_context(0x028a6c, &[0x00000002]);
    // PA_SU_LINE_CNTL
    stream.set_context(0x028a08, &[0x00000008]);
    // PA_SC_LINE_STIPPLE
    stream.set_context(0x028a0c, &[0x40ff0000]);
    // PA_SC_LINE_CNTL
    stream.set_context(0x028bdc, &[0]);
    // PA_CL_CLIP_CNTL
    stream.set_context(0x028810, &[0x01080000]);
    // PA_SU_SC_MODE_CNTL
    stream.set_context(0x028814, &[0x00000240]);
    // PA_SU_POLY_OFFSET_CLAMP, PA_SU_POLY_OFFSET_FRONT_SCALE, PA_SU_POLY_OFFSET_FRONT_OFFSET, PA_SU_POLY_OFFSET_BACK_SCALE, PA_SU_POLY_OFFSET_BACK_OFFSET
    stream.set_context(0x028b7c, &[0, 0, 0, 0, 0]);
    // PA_SU_POLY_OFFSET_DB_FMT_CNTL
    stream.set_context(0x028b78, &[0]);
    // DB_DEPTH_CONTROL
    stream.set_context(0x028800, &[0x00700770]);
    // CB_BLEND0_CONTROL, CB_BLEND1_CONTROL, CB_BLEND2_CONTROL, CB_BLEND3_CONTROL, CB_BLEND4_CONTROL, CB_BLEND5_CONTROL, CB_BLEND6_CONTROL, CB_BLEND7_CONTROL
    stream.set_context(0x028780, &[0, 0, 0, 0, 0, 0, 0, 0]);
    // SX_MRT0_BLEND_OPT, SX_MRT1_BLEND_OPT, SX_MRT2_BLEND_OPT, SX_MRT3_BLEND_OPT, SX_MRT4_BLEND_OPT, SX_MRT5_BLEND_OPT, SX_MRT6_BLEND_OPT, SX_MRT7_BLEND_OPT
    stream.set_context(
        0x028760,
        &[
            0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600,
            0x06000600,
        ],
    );
    // CB_TARGET_MASK
    stream.set_context(0x028238, &[0x0000000f]);
    // CB_COLOR_CONTROL
    stream.set_context(0x028808, &[0x00cc0010]);
    // PA_SC_AA_MASK_X0Y0_X1Y0, PA_SC_AA_MASK_X0Y1_X1Y1
    stream.set_context(0x028c38, &[0xffffffff, 0xffffffff]);
    // PA_SC_AA_CONFIG
    stream.set_context(0x028be0, &[0]);
    // PA_SC_MODE_CNTL_0
    stream.set_context(0x028a48, &[0x00000022]);
    // DB_ALPHA_TO_MASK
    stream.set_context(0x028b70, &[0x00018700]);
    // DB_EQAA
    stream.set_context(0x028804, &[0x00130000]);
    // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL
    stream.set_context(0x028c4c, &[0x00100000]);
    // GE_VRS_RATE
    stream.set_uconfig(0x03098c, &[0]);
    // PA_CL_VRS_CNTL
    stream.set_context(0x028848, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0
    stream.set_context(0x028bf8, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0
    stream.set_context(0x028c08, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0
    stream.set_context(0x028c18, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0
    stream.set_context(0x028c28, &[0]);
    // PA_SU_PRIM_FILTER_CNTL
    stream.set_context(0x02882c, &[0xc0000000]);
    // PA_SC_CENTROID_PRIORITY_0, PA_SC_CENTROID_PRIORITY_1
    stream.set_context(0x028bd4, &[0, 0]);
    // SPI_BARYC_CNTL
    stream.set_context(0x0286e0, &[0]);
    // PA_SC_MODE_CNTL_1
    stream.set_context(0x028a4c, &[0x760201bc]);
    // GE_CNTL
    stream.set_uconfig(0x03096c, &[0x00020080]);
    // VGT_INDEX_TYPE
    stream.set_uconfig_indexed(0x03090c, 2, 0);
    // GE_MULTI_PRIM_IB_RESET_EN
    stream.set_uconfig(0x03092c, &[0]);
    // SPI_SHADER_USER_DATA_PS_2, SPI_SHADER_USER_DATA_PS_3, SPI_SHADER_USER_DATA_PS_4, SPI_SHADER_USER_DATA_PS_5
    stream.set_sh(0x00e, &[0, 0, 0, 0x3f800000]);
    // SPI_SHADER_USER_DATA_VS_2, SPI_SHADER_USER_DATA_VS_3
    stream.set_sh(0x04e, &[0, 0]);
    // SPI_SHADER_PGM_LO_VS, SPI_SHADER_PGM_HI_VS, SPI_SHADER_PGM_RSRC1_VS, SPI_SHADER_PGM_RSRC2_VS
    stream.set_sh(0x048, &[vs_lo, vs_hi, 0x082c0001, 0x00000006]);
    // SPI_VS_OUT_CONFIG
    stream.set_context(0x0286c4, &[0x00000080]);
    // SPI_SHADER_POS_FORMAT
    stream.set_context(0x02870c, &[0x00000004]);
    // PA_CL_VS_OUT_CNTL
    stream.set_context(0x02881c, &[0]);
    // SPI_SHADER_PGM_RSRC3_VS
    stream.set_sh_indexed(0x046, 3, 0x003fffff);
    // SPI_SHADER_LATE_ALLOC_VS
    stream.set_sh(0x047, &[0]);
    // GE_PC_ALLOC
    stream.set_uconfig(0x030980, &[0x000007fe]);
    // SPI_SHADER_PGM_LO_PS, SPI_SHADER_PGM_HI_PS, SPI_SHADER_PGM_RSRC1_PS, SPI_SHADER_PGM_RSRC2_PS
    stream.set_sh(0x008, &[ps_lo, ps_hi, 0x022c0001, 0x00000004]);
    // PA_CL_GB_VERT_CLIP_ADJ, PA_CL_GB_VERT_DISC_ADJ, PA_CL_GB_HORZ_CLIP_ADJ, PA_CL_GB_HORZ_DISC_ADJ
    stream.set_context(0x028be8, &[0x44ffde00, 0x3f800000, 0x447fbe00, 0x3f800000]);
    // PA_SC_CLIPRECT_RULE
    stream.set_context(0x02820c, &[0x0000ffff]);
    // PA_CL_VPORT_XSCALE, PA_CL_VPORT_XOFFSET, PA_CL_VPORT_YSCALE, PA_CL_VPORT_YOFFSET, PA_CL_VPORT_ZSCALE, PA_CL_VPORT_ZOFFSET
    stream.set_context(
        0x02843c,
        &[
            0x42000000, 0x42000000, 0x41800000, 0x41800000, 0x3f800000, 0,
        ],
    );
    // PA_SC_VPORT_ZMIN_0, PA_SC_VPORT_ZMAX_0
    stream.set_context(0x0282d0, &[0, 0x3f800000]);
    // DB_RENDER_OVERRIDE
    stream.set_context(0x02800c, &[0]);
    // PA_SC_VPORT_SCISSOR_0_TL, PA_SC_VPORT_SCISSOR_0_BR
    stream.set_context(0x028250, &[0x80000000, 0x00200040]);
    // VGT_PRIMITIVE_TYPE
    stream.set_uconfig_indexed(0x030908, 1, 0x00000004);
    // GE_VRS_RATE
    stream.set_uconfig(0x03098c, &[0]);
    // PA_CL_VRS_CNTL
    stream.set_context(0x028848, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0
    stream.set_context(0x028bf8, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0
    stream.set_context(0x028c08, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0
    stream.set_context(0x028c18, &[0]);
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0
    stream.set_context(0x028c28, &[0]);
    // PA_SU_PRIM_FILTER_CNTL
    stream.set_context(0x02882c, &[0xc0000000]);
    // PA_SC_CENTROID_PRIORITY_0, PA_SC_CENTROID_PRIORITY_1
    stream.set_context(0x028bd4, &[0, 0]);
    // SPI_BARYC_CNTL
    stream.set_context(0x0286e0, &[0]);
    // PA_SC_MODE_CNTL_1
    stream.set_context(0x028a4c, &[0x760201bc]);
    // SPI_SHADER_USER_DATA_VS_2
    stream.set_sh(0x04e, &[0]);
    Ok(())
}
