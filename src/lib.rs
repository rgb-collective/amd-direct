//! The reusable half of amd-direct: the PS5 (GFX10) instruction model with its RDNA 2 and RDNA 4
//! encoders (`isa`), the raw amdgpu runtime (`amdgpu`: device, buffers at chosen GPU addresses,
//! submission; `pm4`: compute dispatch packets), the reader for the emulator's shader source
//! store (`sources`), and the PS5's texture memory layouts (`tile`). The binary (src/main.rs)
//! holds the experiments and tools built on them.

pub mod amdgpu;
pub mod isa;
pub mod pm4;
pub mod sources;
pub mod tile;
