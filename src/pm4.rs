//! PM4 type-3 packets for the compute ring (MEC) on GFX10.3. Register offsets are dword offsets
//! from the SH register base (0x2C00), the same numbering Kyty's guest pm4.h uses.

pub const COMPUTE_START_X: u32 = 0x204;
pub const COMPUTE_NUM_THREAD_X: u32 = 0x207;
pub const COMPUTE_PGM_LO: u32 = 0x20C;
pub const COMPUTE_PGM_RSRC1: u32 = 0x212;
pub const COMPUTE_RESOURCE_LIMITS: u32 = 0x215;
pub const COMPUTE_STATIC_THREAD_MGMT_SE0: u32 = 0x216;
pub const COMPUTE_STATIC_THREAD_MGMT_SE2: u32 = 0x219;
pub const COMPUTE_TMPRING_SIZE: u32 = 0x218;
pub const COMPUTE_PGM_RSRC3: u32 = 0x228;
pub const COMPUTE_USER_DATA_0: u32 = 0x240;

const IT_NOP: u32 = 0x10;
const IT_DISPATCH_DIRECT: u32 = 0x15;
const IT_SET_SH_REG: u32 = 0x76;

pub const INIT_COMPUTE_SHADER_EN: u32 = 1 << 0;
pub const INIT_FORCE_START_AT_000: u32 = 1 << 2;
pub const INIT_ORDER_MODE: u32 = 1 << 6;
pub const INIT_CS_W32_EN: u32 = 1 << 15;

fn pkt3(op: u32, body_dwords: usize, shader_type_compute: bool) -> u32 {
    (3 << 30)
        | (((body_dwords as u32 - 1) & 0x3FFF) << 16)
        | (op << 8)
        | ((shader_type_compute as u32) << 1)
}

#[derive(Default)]
pub struct Stream {
    pub dw: Vec<u32>,
}

impl Stream {
    pub fn set_sh(&mut self, reg: u32, values: &[u32]) {
        self.dw.push(pkt3(IT_SET_SH_REG, values.len() + 1, false));
        self.dw.push(reg);
        self.dw.extend_from_slice(values);
    }

    pub fn dispatch_direct(&mut self, x: u32, y: u32, z: u32, initiator: u32) {
        self.dw.push(pkt3(IT_DISPATCH_DIRECT, 4, true));
        self.dw.extend_from_slice(&[x, y, z, initiator]);
    }

    /// Pads to the 8-dword IB alignment the CP fetches in.
    pub fn pad(&mut self) {
        while self.dw.len() % 8 != 0 {
            self.dw.push(0xFFFF_1000); // type-2 style NOP filler accepted by gfx10 CP
        }
        let _ = IT_NOP;
    }
}

/// Everything one compute dispatch needs, in the register terms both Kyty's guest PM4 parser and
/// the host CP use.
pub struct Dispatch {
    pub code_va: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub threads: [u32; 3],
    pub groups: [u32; 3],
    pub user_data: Vec<u32>,
    pub wave32: bool,
}

impl Dispatch {
    pub fn emit(&self, s: &mut Stream) {
        s.set_sh(COMPUTE_START_X, &[0, 0, 0]);
        s.set_sh(COMPUTE_STATIC_THREAD_MGMT_SE0, &[0xFFFF_FFFF, 0xFFFF_FFFF]);
        s.set_sh(COMPUTE_STATIC_THREAD_MGMT_SE2, &[0xFFFF_FFFF, 0xFFFF_FFFF]);
        s.set_sh(COMPUTE_RESOURCE_LIMITS, &[0]);
        s.set_sh(COMPUTE_TMPRING_SIZE, &[0]);
        s.set_sh(
            COMPUTE_PGM_LO,
            &[(self.code_va >> 8) as u32, (self.code_va >> 40) as u32],
        );
        s.set_sh(COMPUTE_PGM_RSRC1, &[self.rsrc1, self.rsrc2]);
        s.set_sh(COMPUTE_PGM_RSRC3, &[self.rsrc3]);
        s.set_sh(COMPUTE_NUM_THREAD_X, &self.threads);
        if !self.user_data.is_empty() {
            s.set_sh(COMPUTE_USER_DATA_0, &self.user_data);
        }
        let mut init = INIT_COMPUTE_SHADER_EN | INIT_FORCE_START_AT_000 | INIT_ORDER_MODE;
        if self.wave32 {
            init |= INIT_CS_W32_EN;
        }
        s.dispatch_direct(self.groups[0], self.groups[1], self.groups[2], init);
    }
}

/// COMPUTE_PGM_RSRC1 for GFX10: VGPR blocks, float mode with denormals, DX10 clamp, IEEE,
/// MEM_ORDERED. SGPR count is ignored on GFX10.
pub fn rsrc1(vgprs: u32, wave32: bool) -> u32 {
    let granule = if wave32 { 8 } else { 4 };
    let blocks = vgprs.max(1).div_ceil(granule) - 1;
    blocks | (0xC0 << 12) | (1 << 21) | (1 << 23) | (1 << 30)
}

/// COMPUTE_PGM_RSRC2: user SGPR count, workgroup id X/Y/Z enables, thread id component count.
pub fn rsrc2(user_sgprs: u32, tgid_xyz: [bool; 3], tidig_comp_cnt: u32) -> u32 {
    ((user_sgprs & 0x1F) << 1)
        | ((tgid_xyz[0] as u32) << 7)
        | ((tgid_xyz[1] as u32) << 8)
        | ((tgid_xyz[2] as u32) << 9)
        | ((tidig_comp_cnt & 3) << 11)
}
