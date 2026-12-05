//! PM4 type-3 packets for GFX10.3. SH register offsets are dword offsets from the SH register
//! base (0x2C00), the same numbering Kyty's guest pm4.h uses.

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
const IT_SET_CONTEXT_REG: u32 = 0x69;
const IT_SET_UCONFIG_REG: u32 = 0x79;
const IT_SET_UCONFIG_REG_INDEX: u32 = 0x7a;
const IT_SET_SH_REG_INDEX: u32 = 0x9b;
const IT_NUM_INSTANCES: u32 = 0x2f;
const IT_DRAW_INDEX_2: u32 = 0x27;
const IT_DRAW_INDEX_AUTO: u32 = 0x2d;

const CONTEXT_REG_BASE: u32 = 0x028000;
const UCONFIG_REG_BASE: u32 = 0x030000;
const VGT_PRIMITIVE_TYPE: u32 = 0x030908;
const VGT_INDEX_TYPE: u32 = 0x03090c;
const POINT_LIST: u32 = 1;
const TRIANGLE_LIST: u32 = 4;
const TRIANGLE_STRIP: u32 = 6;
const RECTANGLE_2D: u32 = 7;
const INDEX_SOURCE_DMA: u32 = 0;
const INDEX_SOURCE_AUTO: u32 = 2;

/// GFX10.3 VGT_INDEX_TYPE fields for little-endian index buffers.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum IndexType {
    U16 = 0,
    U32 = 1,
}

impl IndexType {
    fn bytes(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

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

    pub(crate) fn set_sh_indexed(&mut self, register: u32, index: u32, value: u32) {
        self.dw.push(pkt3(IT_SET_SH_REG_INDEX, 2, false));
        self.dw.push(register | index << 28);
        self.dw.push(value);
    }

    pub fn dispatch_direct(&mut self, x: u32, y: u32, z: u32, initiator: u32) {
        self.dw.push(pkt3(IT_DISPATCH_DIRECT, 4, true));
        self.dw.extend_from_slice(&[x, y, z, initiator]);
    }

    /// Emits a GFX10.3 context-register sequence. `register` is the byte address in the
    /// register database. The caller sets legal values for the current graphics pipeline.
    pub(crate) fn set_context(&mut self, register: u32, values: &[u32]) {
        self.dw
            .push(pkt3(IT_SET_CONTEXT_REG, values.len() + 1, false));
        self.dw.push((register - CONTEXT_REG_BASE) / 4);
        self.dw.extend_from_slice(values);
    }

    pub(crate) fn set_uconfig(&mut self, register: u32, values: &[u32]) {
        self.dw
            .push(pkt3(IT_SET_UCONFIG_REG, values.len() + 1, false));
        self.dw.push((register - UCONFIG_REG_BASE) / 4);
        self.dw.extend_from_slice(values);
    }

    pub(crate) fn set_uconfig_indexed(&mut self, register: u32, index: u32, value: u32) {
        self.dw.push(pkt3(IT_SET_UCONFIG_REG_INDEX, 2, false));
        self.dw
            .push((register - UCONFIG_REG_BASE) / 4 | index << 28);
        self.dw.push(value);
    }

    /// Encodes a single-instance GFX10.3 indexed triangle-list draw from an existing index
    /// buffer. Graphics preamble, shader, framebuffer, and synchronization state are required.
    pub fn draw_indexed_triangles(
        &mut self,
        index_buffer: &crate::amdgpu::Buffer<'_>,
        offset: u64,
        available_indices: u32,
        index_count: u32,
        index_type: IndexType,
    ) -> Result<(), String> {
        self.draw_indexed_triangles_instanced(
            index_buffer,
            offset,
            available_indices,
            index_count,
            1,
            index_type,
        )
    }

    pub(crate) fn draw_indexed_triangles_instanced(
        &mut self,
        index_buffer: &crate::amdgpu::Buffer<'_>,
        offset: u64,
        available_indices: u32,
        index_count: u32,
        instances: u32,
        index_type: IndexType,
    ) -> Result<(), String> {
        let unit = index_type.bytes();
        let end = u64::from(available_indices) * unit;
        if !offset.is_multiple_of(unit) || end > index_buffer.size.saturating_sub(offset) {
            return Err("indexed draw exceeds the aligned index buffer range".into());
        }
        let address = index_buffer
            .va
            .checked_add(offset)
            .ok_or("index address overflow")?;
        self.draw_indexed_at_instances(
            address,
            available_indices,
            index_count,
            instances,
            index_type,
        )
    }

    #[cfg(test)]
    fn draw_indexed_at(
        &mut self,
        address: u64,
        available_indices: u32,
        index_count: u32,
        index_type: IndexType,
    ) -> Result<(), String> {
        self.draw_indexed_at_instances(address, available_indices, index_count, 1, index_type)
    }

    pub(crate) fn draw_indexed_at_instances(
        &mut self,
        address: u64,
        available_indices: u32,
        index_count: u32,
        instances: u32,
        index_type: IndexType,
    ) -> Result<(), String> {
        if instances == 0 {
            return Err("indexed draw requires a positive ordered instance count".into());
        }
        if index_count == 0 || index_count > available_indices || !index_count.is_multiple_of(3) {
            return Err(
                "indexed draw requires a nonempty whole triangle list within the index range"
                    .into(),
            );
        }

        // Matches RADV's GFX10.3 VGT primitive/index setup and DRAW_INDEX_2 DMA form.
        self.set_uconfig_indexed(VGT_PRIMITIVE_TYPE, 1, TRIANGLE_LIST);
        self.set_uconfig_indexed(VGT_INDEX_TYPE, 2, index_type as u32);
        self.dw
            .extend([pkt3(IT_NUM_INSTANCES, 1, false), instances]);
        self.dw.push(pkt3(IT_DRAW_INDEX_2, 5, false));
        self.dw.extend([
            available_indices,
            address as u32,
            (address >> 32) as u32,
            index_count,
            INDEX_SOURCE_DMA,
        ]);
        Ok(())
    }

    /// Emits a direct single-instance triangle list with CP-generated indices starting at zero.
    /// Graphics preamble, shader, framebuffer, and synchronization state are required.
    pub fn draw_triangles(&mut self, vertex_count: u32) -> Result<(), String> {
        if vertex_count == 0 || !vertex_count.is_multiple_of(3) {
            return Err("draw requires a nonempty whole triangle list".into());
        }

        self.draw_auto(TRIANGLE_LIST, vertex_count);
        Ok(())
    }

    /// Emit one direct 2D rectangle, using three nonindexed corner vertices.
    pub(crate) fn draw_rectangle(&mut self) {
        self.draw_auto(RECTANGLE_2D, 3);
    }

    /// Emit the two three-corner rectangles in the depth rectangle profile.
    pub(crate) fn draw_depth_rectangle(&mut self) {
        self.draw_auto(RECTANGLE_2D, 6);
    }

    /// Emit one direct triangle strip using four nonindexed vertices.
    pub(crate) fn draw_quad_strip(&mut self) {
        self.draw_auto(TRIANGLE_STRIP, 4);
    }

    pub(crate) fn draw_points(&mut self, point_count: u32) {
        self.draw_auto(POINT_LIST, point_count);
    }

    fn draw_auto(&mut self, primitive: u32, vertex_count: u32) {
        self.set_uconfig_indexed(VGT_PRIMITIVE_TYPE, 1, primitive);
        self.dw.extend([pkt3(IT_NUM_INSTANCES, 1, false), 1]);
        self.dw.extend([
            pkt3(IT_DRAW_INDEX_AUTO, 2, false),
            vertex_count,
            INDEX_SOURCE_AUTO,
        ]);
    }

    /// Pads to the 8-dword IB alignment the CP fetches in.
    pub fn pad(&mut self) {
        while self.dw.len() % 8 != 0 {
            self.dw.push(0xFFFF_1000); // type-2 style NOP filler accepted by gfx10 CP
        }
        let _ = IT_NOP;
    }
}

#[cfg(test)]
mod graphics_tests {
    use super::*;

    #[test]
    fn indexed_triangle_encodes_gfx103_registers_and_dma_source() {
        let mut stream = Stream::default();
        stream
            .draw_indexed_at(0x123_4567_0000, 8, 3, IndexType::U16)
            .unwrap();
        assert_eq!(
            stream.dw,
            [
                0xc001_7a00,
                0x1000_0242,
                4, // VGT_PRIMITIVE_TYPE with index 1
                0xc001_7a00,
                0x2000_0243,
                0, // VGT_INDEX_TYPE with index 2
                0xc000_2f00,
                1, // NUM_INSTANCES
                0xc004_2700,
                8,
                0x4567_0000,
                0x123,
                3,
                0, // DRAW_INDEX_2
            ]
        );
    }

    #[test]
    fn rejects_invalid_index_count_before_emitting() {
        let mut stream = Stream::default();
        assert!(
            stream
                .draw_indexed_at(0x1000, 3, 6, IndexType::U32)
                .is_err()
        );
        assert!(
            stream
                .draw_indexed_at(0x1000, 3, 2, IndexType::U32)
                .is_err()
        );
        assert!(stream.dw.is_empty());
    }

    #[test]
    fn direct_triangle_uses_auto_indices_and_one_instance() {
        let mut stream = Stream::default();
        assert!(stream.draw_triangles(0).is_err());
        assert!(stream.draw_triangles(4).is_err());
        assert!(stream.dw.is_empty());
        stream.draw_triangles(3).unwrap();
        assert_eq!(
            stream.dw,
            [
                0xc001_7a00,
                0x1000_0242,
                4,
                0xc000_2f00,
                1,
                0xc001_2d00,
                3,
                2
            ]
        );
    }

    #[test]
    fn direct_rectangle_uses_gfx10_2d_rectangle_and_three_corners() {
        let mut stream = Stream::default();
        stream.draw_rectangle();
        assert_eq!(
            stream.dw,
            [
                0xc001_7a00,
                0x1000_0242,
                7,
                0xc000_2f00,
                1,
                0xc001_2d00,
                3,
                2
            ]
        );
    }

    #[test]
    fn direct_quad_strip_uses_four_auto_indices_and_one_instance() {
        let mut stream = Stream::default();
        stream.draw_quad_strip();
        assert_eq!(
            stream.dw,
            [
                0xc001_7a00,
                0x1000_0242,
                6,
                0xc000_2f00,
                1,
                0xc001_2d00,
                4,
                2
            ]
        );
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
        self.emit_workgroups(s, self.threads, 0);
    }

    /// Dispatch full workgroups and the specified final partial workgroup on each axis.
    pub(crate) fn emit_partial(&self, s: &mut Stream, partial: [u32; 3]) -> Result<(), String> {
        if self.groups.contains(&0)
            || self
                .threads
                .into_iter()
                .zip(partial)
                .any(|(full, tail)| tail == 0 || tail > full || full > u16::MAX.into())
        {
            return Err("invalid partial compute workgroup dimensions".into());
        }
        let threads = std::array::from_fn(|axis| self.threads[axis] | partial[axis] << 16);
        const PARTIAL_TG_EN: u32 = 1 << 1;
        self.emit_workgroups(s, threads, PARTIAL_TG_EN);
        Ok(())
    }

    fn emit_workgroups(&self, s: &mut Stream, thread_registers: [u32; 3], extra_initiator: u32) {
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
        s.set_sh(COMPUTE_NUM_THREAD_X, &thread_registers);
        if !self.user_data.is_empty() {
            s.set_sh(COMPUTE_USER_DATA_0, &self.user_data);
        }
        let mut init =
            INIT_COMPUTE_SHADER_EN | INIT_FORCE_START_AT_000 | INIT_ORDER_MODE | extra_initiator;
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
