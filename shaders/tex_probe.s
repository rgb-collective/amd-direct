// Hardware probe for PS5-style texture descriptors (see src/tex_probe.rs): one image operation
// per thread on coordinates the CPU supplies, so one program covers every texel of any layout.
// User SGPRs: s[0:1] = parameter block, s2 = workgroup id X. v0 = thread id in the workgroup.
// Parameter block: +0x00 T# (8 dwords), +0x20 S# (4 dwords), +0x30 input records address,
// +0x38 output records address, +0x40 operation number.
// Input record (32 bytes): 4 dwords of coordinates (integers for load/store/resinfo, floats for
// sampling; unused ones ignored), 4 dwords of data for a store. Output record: 4 dwords.
// Operation = group * 8 + dimension; dimension 0 = 2D, 1 = 3D, 2 = 2D array, 3 = cube, 4 = 1D;
// group 0 image_load, 1 image_load_mip, 2 image_store, 3 image_sample_lz, 4 image_sample_l,
// 5 image_get_resinfo. A mip or LOD operand follows the coordinates.
    s_load_dwordx8   s[8:15], s[0:1], 0x00
    s_load_dwordx4   s[16:19], s[0:1], 0x20
    s_load_dwordx4   s[20:23], s[0:1], 0x30
    s_load_dword     s3, s[0:1], 0x40
    s_lshl_b32       s4, s2, 6
    v_add_nc_u32     v0, s4, v0
    v_lshlrev_b32    v1, 5, v0
    v_lshlrev_b32    v2, 4, v0
    s_waitcnt        lgkmcnt(0)
    global_load_dwordx4 v[4:7], v1, s[20:21]
    global_load_dwordx4 v[8:11], v1, s[20:21] offset:16
    v_mov_b32        v12, 0x600df00d
    v_mov_b32        v13, v12
    v_mov_b32        v14, v12
    v_mov_b32        v15, v12
    s_waitcnt        vmcnt(0)
    s_cmp_eq_u32     s3, 0
    s_cbranch_scc1   op0
    s_cmp_eq_u32     s3, 1
    s_cbranch_scc1   op1
    s_cmp_eq_u32     s3, 2
    s_cbranch_scc1   op2
    s_cmp_eq_u32     s3, 3
    s_cbranch_scc1   op3
    s_cmp_eq_u32     s3, 4
    s_cbranch_scc1   op4
    s_cmp_eq_u32     s3, 8
    s_cbranch_scc1   op8
    s_cmp_eq_u32     s3, 9
    s_cbranch_scc1   op9
    s_cmp_eq_u32     s3, 10
    s_cbranch_scc1   op10
    s_cmp_eq_u32     s3, 11
    s_cbranch_scc1   op11
    s_cmp_eq_u32     s3, 12
    s_cbranch_scc1   op12
    s_cmp_eq_u32     s3, 16
    s_cbranch_scc1   op16
    s_cmp_eq_u32     s3, 17
    s_cbranch_scc1   op17
    s_cmp_eq_u32     s3, 18
    s_cbranch_scc1   op18
    s_cmp_eq_u32     s3, 19
    s_cbranch_scc1   op19
    s_cmp_eq_u32     s3, 20
    s_cbranch_scc1   op20
    s_cmp_eq_u32     s3, 24
    s_cbranch_scc1   op24
    s_cmp_eq_u32     s3, 25
    s_cbranch_scc1   op25
    s_cmp_eq_u32     s3, 26
    s_cbranch_scc1   op26
    s_cmp_eq_u32     s3, 27
    s_cbranch_scc1   op27
    s_cmp_eq_u32     s3, 28
    s_cbranch_scc1   op28
    s_cmp_eq_u32     s3, 32
    s_cbranch_scc1   op32
    s_cmp_eq_u32     s3, 33
    s_cbranch_scc1   op33
    s_cmp_eq_u32     s3, 34
    s_cbranch_scc1   op34
    s_cmp_eq_u32     s3, 35
    s_cbranch_scc1   op35
    s_cmp_eq_u32     s3, 36
    s_cbranch_scc1   op36
    s_cmp_eq_u32     s3, 40
    s_cbranch_scc1   op40
    s_cmp_eq_u32     s3, 41
    s_cbranch_scc1   op41
    s_cmp_eq_u32     s3, 42
    s_cbranch_scc1   op42
    s_cmp_eq_u32     s3, 43
    s_cbranch_scc1   op43
    s_cmp_eq_u32     s3, 44
    s_cbranch_scc1   op44
    s_branch         done
op0:
    image_load v[12:15], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_branch         done
op1:
    image_load v[12:15], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_branch         done
op2:
    image_load v[12:15], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    s_branch         done
op3:
    image_load v[12:15], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    s_branch         done
op4:
    image_load v[12:15], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D
    s_branch         done
op8:
    image_load_mip v[12:15], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_branch         done
op9:
    image_load_mip v[12:15], v[4:7], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_branch         done
op10:
    image_load_mip v[12:15], v[4:7], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    s_branch         done
op11:
    image_load_mip v[12:15], v[4:7], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    s_branch         done
op12:
    image_load_mip v[12:15], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D
    s_branch         done
op16:
    image_store v[8:11], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_branch         done
op17:
    image_store v[8:11], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_branch         done
op18:
    image_store v[8:11], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    s_branch         done
op19:
    image_store v[8:11], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    s_branch         done
op20:
    image_store v[8:11], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D
    s_branch         done
op24:
    image_sample_lz v[12:15], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_branch         done
op25:
    image_sample_lz v[12:15], v[4:6], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_branch         done
op26:
    image_sample_lz v[12:15], v[4:6], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    s_branch         done
op27:
    image_sample_lz v[12:15], v[4:6], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    s_branch         done
op28:
    image_sample_lz v[12:15], v4, s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_1D
    s_branch         done
op32:
    image_sample_l v[12:15], v[4:6], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_branch         done
op33:
    image_sample_l v[12:15], v[4:7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_branch         done
op34:
    image_sample_l v[12:15], v[4:7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    s_branch         done
op35:
    image_sample_l v[12:15], v[4:7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    s_branch         done
op36:
    image_sample_l v[12:15], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_1D
    s_branch         done
op40:
    image_get_resinfo v[12:15], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_branch         done
op41:
    image_get_resinfo v[12:15], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D
    s_branch         done
op42:
    image_get_resinfo v[12:15], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    s_branch         done
op43:
    image_get_resinfo v[12:15], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    s_branch         done
op44:
    image_get_resinfo v[12:15], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D
    s_branch         done
done:
    s_waitcnt        vmcnt(0)
    global_store_dwordx4 v2, v[12:15], s[22:23]
    s_waitcnt_vscnt  null, 0x0
    s_endpgm
