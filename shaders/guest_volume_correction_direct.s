// GFX1036 wave64, local size 4×4×4. Six user SGPRs, local SRT in s[4:5].
// Re-encodes the digest-gated 2cb9 stencil with direct loads of its six halo values.
.text
.p2align 8
.globl correction_direct
correction_direct:
    v_lshl_add_u32 v4, s6, 2, v0
    v_lshl_add_u32 v5, s7, 2, v1
    v_lshl_add_u32 v6, s8, 2, v2
    v_add_nc_u32_e32 v7, 1, v4
    v_add_nc_u32_e32 v8, 1, v5
    v_add_nc_u32_e32 v9, 1, v6
    s_load_dwordx8 s[8:15], s[4:5], 0x30
    s_load_dwordx8 s[16:23], s[4:5], 0x50
    s_load_dwordx4 s[24:27], s[4:5], 0
    s_waitcnt lgkmcnt(0)
    s_buffer_load_dword s28, s[24:27], 0xac
    s_buffer_load_dword s29, s[24:27], 0xc4
    image_load v10, v[7:9], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)

    v_cmpx_class_f32_sdwa v10, 3 src0_sel:DWORD src1_sel:DWORD
    s_cbranch_execz .Lfinite
    v_mov_b32_e32 v0, 0
    v_mov_b32_e32 v1, 0
    v_mov_b32_e32 v2, 0
    v_mov_b32_e32 v3, 0
    image_store v[0:3], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_waitcnt_vscnt null, 0

.Lfinite:
    s_not_b64 exec, exec
    s_cbranch_execz .Ldone
    image_load v[0:3], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)

    // v14/v15 = X−/X+, v16/v17 = Y−/Y+, v18/v19 = Z−/Z+.
    v_add_nc_u32_e32 v11, -1, v7
    v_mov_b32_e32 v12, v8
    v_mov_b32_e32 v13, v9
    image_load v14, v[11:13], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_add_nc_u32_e32 v11, 1, v7
    image_load v15, v[11:13], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)

    v_mov_b32_e32 v11, v7
    v_add_nc_u32_e32 v12, -1, v8
    image_load v16, v[11:13], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_add_nc_u32_e32 v12, 1, v8
    image_load v17, v[11:13], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)

    v_mov_b32_e32 v12, v8
    v_add_nc_u32_e32 v13, -1, v9
    image_load v18, v[11:13], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_add_nc_u32_e32 v13, 1, v9
    image_load v19, v[11:13], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)

    v_cmp_u_f32_e32 vcc, v14, v14
    v_cndmask_b32_e32 v14, v14, v10, vcc
    v_cmp_u_f32_e32 vcc, v15, v15
    v_cndmask_b32_e32 v15, v15, v10, vcc
    v_cmp_u_f32_e32 vcc, v16, v16
    v_cndmask_b32_e32 v16, v16, v10, vcc
    v_cmp_u_f32_e32 vcc, v17, v17
    v_cndmask_b32_e32 v17, v17, v10, vcc
    v_cmp_u_f32_e32 vcc, v18, v18
    v_cndmask_b32_e32 v18, v18, v10, vcc
    v_cmp_u_f32_e32 vcc, v19, v19
    v_cndmask_b32_e32 v19, v19, v10, vcc
    s_waitcnt lgkmcnt(0)

    // Scalar +0xac already contains the reciprocal. Keep separate multiply/add
    // and the same min-then-max ordering as the verified original lowering.
    v_mul_f32_sdwa v20, -0.5, s28 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
    v_sub_f32_e32 v19, v19, v18
    v_mul_f32_e64 v21, v19, v20
    v_add_f32_e64 v2, v21, v2
    v_sub_f32_e32 v15, v15, v14
    v_sub_f32_e32 v17, v17, v16
    v_min_f32_e32 v2, s29, v2
    v_mul_f32_e64 v21, v15, v20
    v_add_f32_e64 v0, v21, v0
    v_mul_f32_e64 v21, v17, v20
    v_add_f32_e64 v1, v21, v1
    v_max_f32_sdwa v2, -s29, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
    v_min_f32_e32 v0, s29, v0
    v_min_f32_e32 v1, s29, v1
    v_max_f32_sdwa v0, -s29, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
    v_max_f32_sdwa v1, -s29, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
    image_store v[0:3], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_waitcnt_vscnt null, 0

.Ldone:
    s_endpgm
    .rept 64
    s_code_end
    .endr
