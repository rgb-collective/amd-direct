// Controlled diagnostic only. Merged NGG VS, v5 indexes the triangle, v8 offsets each instance.
.text
s_bfe_u32 s1, s3, 0x80008
s_and_b32 s0, s3, 0xff
s_lshl_b32 s2, s1, 12
s_or_b32 m0, s0, s2
s_nop 0
s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
s_sub_i32 s2, 64, s1
s_lshr_b64 exec, -1, s2
exp prim v0, off, off, off done
s_sub_i32 s2, 64, s0
s_waitcnt expcnt(0)
s_lshr_b64 exec, -1, s2
s_cbranch_execz .Ldone
v_cmp_eq_u32_e32 vcc, 1, v5
v_mov_b32_e32 v9, -0.75
v_mov_b32_e32 v10, -0.625
v_cndmask_b32_e32 v9, v9, v10, vcc
v_cvt_f32_u32_e32 v10, v8
v_fmac_f32_e32 v9, 0.2, v10
v_cmp_eq_u32_e32 vcc, 2, v5
v_mov_b32_e32 v11, -0.5
v_mov_b32_e32 v12, -0.1
v_cndmask_b32_e32 v10, v11, v12, vcc
v_mov_b32_e32 v11, 0.25
v_mov_b32_e32 v12, 1.0
exp pos0 v9, v10, v11, v12 done
v_mov_b32_e32 v11, 0
exp param0 v11, v11, v11, v11
exp param1 v11, v11, v11, v11
exp param2 v11, v11, v11, v11
exp param3 v11, v11, v11, v11
exp param4 v11, v11, v11, v11
exp param5 v11, v11, v11, v11
exp param6 v11, v11, v11, v11
exp param7 v11, v11, v11, v11
exp param8 v11, v11, v11, v11
.Ldone:
s_endpgm
