// Hardware probe: do LDS atomics that collide on one address return in lane order?
// 256 threads a workgroup (four wave64 waves). Every thread adds 1 << (8 * wave) to LDS[0] and
// stores the byte of its own wave from the value it got back, which is its rank among the
// threads of its wave, at output[workgroup * 256 + thread].
// User SGPRs: s[0:1] = output address. s2 = workgroup ID.
.text
.p2align 8
.globl lds_order_probe
lds_order_probe:
    v_lshrrev_b32_e32 v1, 6, v0
    v_lshlrev_b32_e32 v1, 3, v1
    v_mov_b32_e32 v2, 1
    v_lshlrev_b32_e32 v2, v1, v2
    v_mov_b32_e32 v3, 0
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_saveexec_b64 s[4:5], vcc
    ds_write_b32 v3, v3
    s_mov_b64 exec, s[4:5]
    s_waitcnt lgkmcnt(0)
    s_barrier
    ds_add_rtn_u32 v4, v3, v2
    s_waitcnt lgkmcnt(0)
    v_lshrrev_b32_e32 v4, v1, v4
    v_and_b32_e32 v4, 0xff, v4
    v_mov_b32_e32 v5, s2
    v_lshlrev_b32_e32 v5, 8, v5
    v_add_nc_u32_e32 v5, v5, v0
    v_lshlrev_b32_e32 v5, 2, v5
    global_store_dword v5, v4, s[0:1]
    s_endpgm
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
