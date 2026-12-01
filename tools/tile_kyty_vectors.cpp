// Prints, for each texture description read from stdin, where the emulator's own layout code
// (KytyPS5 src/graphics/guest_gpu/tile.cpp) puts the texture's elements: the layout's sizes and
// a hash of every element's byte offset. tools/tile_kyty_vectors.py builds and runs this and
// turns the output into src/tile/kyty_vectors.rs.
//
// Input lines:  mode format width height depth levels layers volume
// Output lines: the input, then total_size slice_size first_tail_level elements hash
//
// The offsets are formed the way the emulator's reference converter forms them
// (tests/ShaderRecompilerComputeTests.cpp, convert_reference): block index from the element's
// coordinates, in-block offset from TileGetBlockOffset, XORed with TileGetBlockXor of the block's
// position. The hash is FNV-1a over the offsets as little-endian 64-bit values, levels in
// order, each slice by slice and row by row.
#include "graphics/guest_gpu/tile.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

using namespace Libs::Graphics;

static uint64_t g_hash;
static uint64_t g_elements;

static void Add(uint64_t offset) {
	for (int i = 0; i < 8; i++) {
		g_hash ^= (offset >> (8 * i)) & 0xff;
		g_hash *= 0x100000001b3ull;
	}
	g_elements++;
}

int main() {
	unsigned mode, format, width, height, depth, levels, layers, volume;
	while (std::scanf("%u %u %u %u %u %u %u %u", &mode, &format, &width, &height, &depth, &levels,
	                  &layers, &volume) == 8) {
		const auto fmt  = static_cast<Prospero::BufferFormat>(format);
		const auto tile = static_cast<Prospero::TileMode>(mode);
		g_hash          = 0xcbf29ce484222325ull;
		g_elements      = 0;
		uint64_t total = 0, slice = 0;
		uint32_t first_tail = levels;
		TileTextureElementLayout element {};
		if (!TileGetTextureElementLayout(fmt, element)) {
			std::printf("%u %u %u %u %u %u %u %u unsupported\n", mode, format, width, height, depth,
			            levels, layers, volume);
			continue;
		}
		const auto elements = [&](uint32_t texels, uint32_t level, uint32_t per) {
			return (std::max(texels >> level, 1u) + per - 1u) / per;
		};
		if (tile == Prospero::TileMode::kLinear) {
			TileSizeAlign  size {};
			TileSizeOffset sizes[16] {};
			TilePaddedSize padded[16] {};
			TileGetTextureSize(fmt, width, height, levels, tile, &size, sizes, padded);
			const uint32_t planes = volume ? depth : layers;
			slice                 = size.size;
			total                 = slice * planes;
			for (uint32_t level = 0; level < levels; level++) {
				const uint32_t w     = elements(width, level, element.texel_width);
				const uint32_t h     = elements(height, level, element.texel_height);
				const uint32_t d     = volume ? std::max(depth >> level, 1u) : layers;
				const uint64_t pitch = padded[level].width / element.texel_width;
				for (uint32_t z = 0; z < d; z++)
					for (uint32_t y = 0; y < h; y++)
						for (uint32_t x = 0; x < w; x++)
							Add(z * slice + sizes[level].offset + (y * pitch + x) * element.bytes);
			}
		} else {
			TileSurfaceLayout            layout {};
			TileMipLayout                mips[16];
			const TileSurfaceDescription description {
			    fmt, tile, volume ? TileSurfaceDimension::Dim3D : TileSurfaceDimension::Dim2D,
			    width, height, depth, levels, layers};
			if (!TileGetTiledTextureLayout(description, layout, mips)) {
				std::printf("%u %u %u %u %u %u %u %u unsupported\n", mode, format, width, height,
				            depth, levels, layers, volume);
				continue;
			}
			const auto& block = layout.texture.block;
			total             = layout.total_size;
			slice             = layout.block_slice_size;
			first_tail        = layout.first_tail_level;
			for (uint32_t level = 0; level < levels; level++) {
				const auto&    mip     = mips[level];
				const uint32_t w       = elements(width, level, element.texel_width);
				const uint32_t h       = elements(height, level, element.texel_height);
				const uint32_t d       = volume ? std::max(depth >> level, 1u) : layers;
				const bool     tail    = level >= layout.first_tail_level;
				const uint64_t columns = (mip.pitch + block.block_width - 1u) / block.block_width;
				for (uint32_t z = 0; z < d; z++)
					for (uint32_t y = 0; y < h; y++)
						for (uint32_t x = 0; x < w; x++) {
							const uint32_t bx = tail ? 0 : x / block.block_width;
							const uint32_t by = tail ? 0 : y / block.block_height;
							const uint32_t bz = z / block.block_depth;
							const uint32_t lx = tail ? x + mip.tail_x : x % block.block_width;
							const uint32_t ly = tail ? y + mip.tail_y : y % block.block_height;
							const uint32_t lz = z % block.block_depth;
							uint32_t       local = 0, block_xor = 0;
							if (!TileGetBlockOffset(block, lx, ly, lz, local) ||
							    !TileGetBlockXor(block, bx, by, bz, block_xor)) {
								std::fprintf(stderr, "no offset for %u %u %u\n", x, y, z);
								return 1;
							}
							Add(mip.offset + uint64_t {bz} * layout.block_slice_size +
							    (by * columns + bx) * block.block_size + (local ^ block_xor));
						}
			}
		}
		std::printf("%u %u %u %u %u %u %u %u %" PRIu64 " %" PRIu64 " %u %" PRIu64 " %" PRIu64 "\n",
		            mode, format, width, height, depth, levels, layers, volume, total, slice,
		            first_tail, g_elements, g_hash);
	}
	return 0;
}
