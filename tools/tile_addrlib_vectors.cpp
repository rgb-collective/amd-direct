// Prints, for each texture description read from stdin, where Mesa's addrlib puts the texture's
// elements: the surface sizes and a hash of every element's byte offset. The library is built
// from its own source (tools/tile_addrlib_vectors.py does that) and set up as the PS5 behaves: a
// GFX10 part with 16 pipes, a 256-byte pipe interleave, no RB+, and the depth mip-tail fix.
//
// Input lines:  mode format width height depth levels layers volume pipe_bank_xor
// Output lines: the input, then total_size slice_size first_tail_level elements hash,
//               or "unsupported" when addrlib refuses the description.
//
// slice_size is the distance between slices that each hold a whole mip chain: an array layer or
// depth plane with thin blocks, one block depth of planes with thick blocks. The hash is FNV-1a
// over the offsets as little-endian 64-bit values, levels in order, each slice by slice and row
// by row.
//
// Arguments, all optional: chip revision (default 0x14, the first Navi14 revision: Navi10
// itself lacks the depth mip-tail fix), log2 of the pipe count (default 4), chip family (default
// FAMILY_NV), log2 of the packer count (default 0; RB+ parts only).
#include "addrinterface.h"
#include "addrlib2.h"
#include "amdgpu_asic_addr.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Addr {
Lib* SiHwlInit(const Client*) { return nullptr; }
Lib* CiHwlInit(const Client*) { return nullptr; }
Lib* Gfx9HwlInit(const Client*) { return nullptr; }
Lib* Gfx11HwlInit(const Client*) { return nullptr; }
Lib* Gfx12HwlInit(const Client*) { return nullptr; }
} // namespace Addr

// Only the preferred-setting query uses these; no layout computation does.
BOOL_32 Addr2IsBlockTypeAvailable(ADDR2_BLOCK_SET, AddrBlockType) { std::abort(); }
BOOL_32 Addr2BlockTypeWithinMemoryBudget(UINT_64, UINT_64, UINT_32, UINT_32, DOUBLE, BOOL_32) { std::abort(); }

static void* ADDR_API Alloc(const ADDR_ALLOCSYSMEM_INPUT* in) { return std::malloc(in->sizeInBytes); }
static ADDR_E_RETURNCODE ADDR_API Free(const ADDR_FREESYSMEM_INPUT* in) {
	std::free(in->pVirtAddr);
	return ADDR_OK;
}

static uint64_t g_hash, g_elements;
static void Add(uint64_t offset) {
	for (int i = 0; i < 8; i++) {
		g_hash ^= (offset >> (8 * i)) & 0xff;
		g_hash *= 0x100000001b3ull;
	}
	g_elements++;
}

int main(int argc, char** argv) {
	const unsigned revision = argc > 1 ? std::strtoul(argv[1], nullptr, 0) : 0x14;
	const unsigned pipes    = argc > 2 ? std::strtoul(argv[2], nullptr, 0) : 4;
	const unsigned family   = argc > 3 ? std::strtoul(argv[3], nullptr, 0) : FAMILY_NV;
	const unsigned pkrs     = argc > 4 ? std::strtoul(argv[4], nullptr, 0) : 0;

	ADDR_CREATE_INPUT  cin {};
	ADDR_CREATE_OUTPUT cout {};
	cin.size                  = sizeof(cin);
	cout.size                 = sizeof(cout);
	cin.chipEngine            = CIASICIDGFXENGINE_ARCTICISLAND;
	cin.chipFamily            = family;
	cin.chipRevision          = revision;
	cin.callbacks.allocSysMem = Alloc;
	cin.callbacks.freeSysMem  = Free;
	cin.regValue.gbAddrConfig = pipes | (0u << 3) | (pkrs << 8); // NUM_PIPES, 256-byte interleave, NUM_PKRS
	if (Addr::Lib::Create(&cin, &cout) != ADDR_OK) {
		std::fprintf(stderr, "addrlib create failed\n");
		return 1;
	}
	auto* lib = Addr::V2::Lib::GetLib(cout.hLib);

	unsigned mode, format, width, height, depth, levels, layers, volume, pbxor;
	while (std::scanf("%u %u %u %u %u %u %u %u %u", &mode, &format, &width, &height, &depth,
	                  &levels, &layers, &volume, &pbxor) == 9) {
		unsigned   bpp = 0, per = 1;
		AddrFormat fmt = ADDR_FMT_INVALID;
		switch (format) {
			case 1: bpp = 8; break;
			case 7: bpp = 16; break;
			case 56: bpp = 32; break;
			case 71: bpp = 64; break;
			case 77: bpp = 128; break;
			case 169: bpp = 64, per = 4, fmt = ADDR_FMT_BC1; break;
			case 173: bpp = 128, per = 4, fmt = ADDR_FMT_BC3; break;
			default: std::fprintf(stderr, "format %u\n", format); return 1;
		}
		ADDR2_SURFACE_FLAGS flags {};
		flags.texture = 1;
		if (mode == ADDR_SW_64KB_Z_X) flags.depth = 1;
		if (mode == ADDR_SW_64KB_R_X) flags.color = 1;
		if (mode == ADDR_SW_64KB_S_T) flags.prt = 1;

		ADDR2_MIP_INFO                    mips[16] {};
		ADDR2_COMPUTE_SURFACE_INFO_INPUT  in {};
		ADDR2_COMPUTE_SURFACE_INFO_OUTPUT out {};
		in.size         = sizeof(in);
		out.size        = sizeof(out);
		out.pMipInfo    = mips;
		// The linear path does not write this field.
		out.firstMipIdInTail = levels;
		in.flags        = flags;
		in.swizzleMode  = static_cast<AddrSwizzleMode>(mode);
		in.resourceType = volume ? ADDR_RSRC_TEX_3D : ADDR_RSRC_TEX_2D;
		in.format       = fmt;
		in.bpp          = fmt == ADDR_FMT_INVALID ? bpp : 0;
		in.width        = width;
		in.height       = height;
		in.numSlices    = volume ? depth : layers;
		in.numMipLevels = levels;
		in.numSamples   = 1;
		in.numFrags     = 1;
		const auto rc   = lib->ComputeSurfaceInfo(&in, &out);
		if (rc != ADDR_OK) {
			std::printf("%u %u %u %u %u %u %u %u %u unsupported\n", mode, format, width, height,
			            depth, levels, layers, volume, pbxor);
			continue;
		}
		g_hash     = 0xcbf29ce484222325ull;
		g_elements = 0;
		bool failed = false;
		for (unsigned level = 0; level < levels && !failed; level++) {
			const unsigned w = (std::max(width >> level, 1u) + per - 1) / per;
			const unsigned h = (std::max(height >> level, 1u) + per - 1) / per;
			const unsigned d = volume ? std::max(depth >> level, 1u) : layers;
			for (unsigned z = 0; z < d && !failed; z++)
				for (unsigned y = 0; y < h && !failed; y++)
					for (unsigned x = 0; x < w; x++) {
						ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT  ain {};
						ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT aout {};
						ain.size            = sizeof(ain);
						aout.size           = sizeof(aout);
						ain.x               = x;
						ain.y               = y;
						ain.slice           = z;
						ain.mipId           = level;
						ain.swizzleMode     = in.swizzleMode;
						ain.flags           = flags;
						ain.resourceType    = in.resourceType;
						ain.bpp             = bpp;
						ain.unalignedWidth  = (width + per - 1) / per;
						ain.unalignedHeight = (height + per - 1) / per;
						ain.numSlices       = in.numSlices;
						ain.numMipLevels    = levels;
						ain.numSamples      = 1;
						ain.numFrags        = 1;
						ain.pipeBankXor     = pbxor;
						const auto arc      = lib->ComputeSurfaceAddrFromCoord(&ain, &aout);
						if (arc != ADDR_OK) {
							std::printf("%u %u %u %u %u %u %u %u %u unsupported\n", mode, format,
							            width, height, depth, levels, layers, volume, pbxor);
							failed = true;
							break;
						}
						Add(aout.addr);
					}
		}
		if (failed) continue;
		const uint64_t slice = out.sliceSize * out.blockSlices;
		std::printf("%u %u %u %u %u %u %u %u %u %" PRIu64 " %" PRIu64 " %u %" PRIu64 " %" PRIu64 "\n",
		            mode, format, width, height, depth, levels, layers, volume, pbxor,
		            static_cast<uint64_t>(out.surfSize), slice, out.firstMipIdInTail, g_elements,
		            g_hash);
	}
	return 0;
}
