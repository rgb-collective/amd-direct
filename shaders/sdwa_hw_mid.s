// SDWA differential test, part 2 of 3: stores what the SDWA instruction left behind (v1-v3, EXEC,
// VCC, s20-s23) at output dwords 0-10 with EXEC restored, then sets up the same register state
// again for the lowered sequence.
    s_mov_b64        s[24:25], exec
    s_mov_b64        exec, s[16:17]
    global_store_dword v7, v1, s[0:1]
    global_store_dword v7, v2, s[0:1] offset:4
    global_store_dword v7, v3, s[0:1] offset:8
    v_mov_b32        v15, s24
    global_store_dword v7, v15, s[0:1] offset:12
    v_mov_b32        v15, s25
    global_store_dword v7, v15, s[0:1] offset:16
    v_mov_b32        v15, vcc_lo
    global_store_dword v7, v15, s[0:1] offset:20
    v_mov_b32        v15, vcc_hi
    global_store_dword v7, v15, s[0:1] offset:24
    v_mov_b32        v15, s20
    global_store_dword v7, v15, s[0:1] offset:28
    v_mov_b32        v15, s21
    global_store_dword v7, v15, s[0:1] offset:32
    v_mov_b32        v15, s22
    global_store_dword v7, v15, s[0:1] offset:36
    v_mov_b32        v15, s23
    global_store_dword v7, v15, s[0:1] offset:40
    v_mov_b32        v1, v12
    v_mov_b32        v2, v13
    v_mov_b32        v3, v14
    v_not_b32        v8, v12
    v_not_b32        v9, v13
    v_not_b32        v10, v14
    v_mov_b32        v11, 0xdeadbeef
    s_mov_b32        s20, s8
    s_mov_b32        s21, s9
    s_mov_b32        s22, s10
    s_mov_b32        s23, s11
    s_mov_b64        vcc, s[12:13]
    s_and_b64        exec, s[16:17], s[14:15]
    s_bitcmp1_b32    s11, 0
