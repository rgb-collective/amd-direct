// Exact 53678546e373e8e7 stencil equation on GFX1036 without LDS.
// s[4:5] local SRT; s[6:8] TGID.xyz; v[0:2] TID.xyz.
.text
.p2align 8
relaxation_direct:
    // Both views have a one-voxel border around the logical core.
    v_lshl_add_u32 v3, s6, 2, v0
    v_lshl_add_u32 v4, s7, 2, v1
    v_lshl_add_u32 v5, s8, 2, v2
    v_add_nc_u32_e32 v3, 1, v3
    v_add_nc_u32_e32 v4, 1, v4
    v_add_nc_u32_e32 v5, 1, v5

    s_load_dwordx4 s[8:11], s[4:5], 0
    s_load_dwordx8 s[12:19], s[4:5], 0x10
    s_load_dwordx8 s[20:27], s[4:5], 0x30
    s_waitcnt lgkmcnt(0)
    s_buffer_load_dword s6, s[8:11], 0xa8

    // v6 is source-center R (NaN selects an untouched destination).
    // v7 is source-center G (the forcing term in the relaxation equation).
    image_load v[6:7], v[3:5], s[20:27] dmask:0x3 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v6, v6
    s_andn2_b64 exec, exec, vcc
    s_cbranch_execz .Ldone

    // The original sequential sum order is -X, +X, +Y, -Y, +Z, -Z.
    // Read each neighbor through the source SRV, then substitute center for NaN.
    v_add_nc_u32_e32 v8, -1, v3
    image_load v9, [v8, v4, v5], s[20:27] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v9, v9
    v_cndmask_b32_e32 v9, v9, v6, vcc

    v_add_nc_u32_e32 v8, 1, v3
    image_load v10, [v8, v4, v5], s[20:27] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v10, v10
    v_cndmask_b32_e32 v10, v10, v6, vcc
    v_add_f32_e32 v9, v9, v10

    v_add_nc_u32_e32 v8, 1, v4
    image_load v10, [v3, v8, v5], s[20:27] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v10, v10
    v_cndmask_b32_e32 v10, v10, v6, vcc
    v_add_f32_e32 v9, v9, v10

    v_add_nc_u32_e32 v8, -1, v4
    image_load v10, [v3, v8, v5], s[20:27] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v10, v10
    v_cndmask_b32_e32 v10, v10, v6, vcc
    v_add_f32_e32 v9, v9, v10

    v_add_nc_u32_e32 v8, 1, v5
    image_load v10, [v3, v4, v8], s[20:27] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v10, v10
    v_cndmask_b32_e32 v10, v10, v6, vcc
    v_add_f32_e32 v9, v9, v10

    v_add_nc_u32_e32 v8, -1, v5
    image_load v10, [v3, v4, v8], s[20:27] dmask:0x1 dim:SQ_RSRC_IMG_3D
    s_waitcnt vmcnt(0)
    v_cmp_u_f32_e32 vcc, v10, v10
    v_cndmask_b32_e32 v10, v10, v6, vcc
    v_add_f32_e32 v9, v9, v10

    // Read only old G of the same destination texel. The source is immutable.
    image_load v1, v[3:5], s[12:19] dmask:0x2 dim:SQ_RSRC_IMG_3D
    s_waitcnt lgkmcnt(0)
    v_mul_f32_sdwa v0, s6, -s6 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
    v_mul_f32_e32 v10, v7, v0
    v_add_f32_e32 v9, v10, v9
    v_mul_f32_e32 v0, 0x3e2aaaab, v9
    s_waitcnt vmcnt(0)
    image_store v[0:1], v[3:5], s[12:19] dmask:0x3 dim:SQ_RSRC_IMG_3D
    s_waitcnt_vscnt null, 0
.Ldone:
    s_endpgm
