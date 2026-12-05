// Controlled diagnostic only. Original B591/390E ancillary transform and three MRT + Z exports.
.text
s_mov_b64 s[0:1], exec
s_wqm_b64 exec, exec
s_andn2_b64 s[2:3], exec, s[0:1]
v_bfe_u32 v4, v4, 8, 1
v_cmp_eq_u32_e32 vcc, 1, v4
s_or_b32 s20, vcc_lo, vcc_hi
s_quadmask_b64 vcc, vcc
s_lshl_b32 s39, vcc_lo, 12
s_cmp_lg_u32 s39, 0
s_cselect_b32 s6, 0x3c00, 0
s_or_b32 s7, s2, s3
s_cselect_b32 s7, 0x3c000000, 0
s_or_b32 s6, s6, s7
s_cmp_lg_u32 s20, 0
s_cselect_b32 s7, 0x3c00, 0
s_or_b32 s7, s7, 0x3c000000
v_mov_b32_e32 v0, s6
v_mov_b32_e32 v1, s7
v_mov_b32_e32 v2, 0x3c003c00
v_mov_b32_e32 v3, 0.5
s_mov_b64 exec, s[0:1]
exp mrt0 v0, v0, v1, v1 compr vm
exp mrt1 v2, v2, v2, v2 compr
exp mrtz v3, off, off, off
exp mrt2 v2, v2, off, off done compr
s_endpgm
