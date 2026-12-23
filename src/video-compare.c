// The comparison behind briefChanges in video-events.ts, which embeds this file compiled:
// clang --target=wasm32 -msimd128 -Os -nostdlib -Wl,--no-entry,--strip-all,-z,stack-size=4096 -o - src/video-compare.c | base64 -w0
#include <wasm_simd128.h>
#define CELLS (128 * 72 * 3 / 2)
#define BLOCK 128  // Spots per call. Their changes at every moment fit in a CPU's L2 cache.
#define FRAMES 9216
#define EXPORT(name) __attribute__((export_name(#name))) name
typedef unsigned char u8;

static u8 rows[FRAMES * BLOCK] __attribute__((aligned(16))), hit[FRAMES];
static float usual[CELLS] __attribute__((aligned(16))), scores[FRAMES];
extern u8 __heap_base;
static u8 *frames;

u8 *EXPORT(input)(void) { return frames = (u8 *)(((unsigned long)&__heap_base + 15) & ~15ul); }
float *EXPORT(output)(void) { return scores; }

// How far a frame stands out from the ones a lag before and after, beyond their own difference.
static inline v128_t change(const u8 *now, int lag) {
	v128_t b = wasm_v128_load(now - lag * CELLS), n = wasm_v128_load(now), a = wasm_v128_load(now + lag * CELLS);
#define DIFF(p, q) wasm_v128_or(wasm_u8x16_sub_sat(p, q), wasm_u8x16_sub_sat(q, p))
	return wasm_u8x16_sub_sat(wasm_u8x16_min(DIFF(n, b), DIFF(n, a)), DIFF(b, a));
}

// Learn how much each of BLOCK spots changes anyway, and mark the moments that exceed it.
void EXPORT(learn)(int count, int lag, int block) {
	int first = lag, last = count - lag, rare = (last - first) * 3 / 1000;
	for (int c = 0; c < BLOCK; c += 16) {
		const u8 *spot = frames + block * BLOCK + c;
		// The strongest change at each spot, when it began, and the strongest at any other time.
		// One steady change shows for at most the lag, so anything later is another one.
		u8 most[16] = {0}, other[16] = {0};
		int began[16] = {0};
		v128_t rest = wasm_u8x16_splat(0);
		for (int i = first; i < last; i++) {
			v128_t x = change(spot + i * CELLS, lag);
			wasm_v128_store(rows + i * BLOCK + c, x);
			if (!wasm_v128_any_true(wasm_u8x16_gt(x, rest))) continue;
			const u8 *row = rows + i * BLOCK + c;
			for (int k = 0; k < 16; k++) {
				if (row[k] <= other[k]) continue;
				int later = i - began[k] > lag;
				if (row[k] > most[k]) {
					if (later) other[k] = most[k];
					most[k] = row[k];
					began[k] = i;
				} else if (later) other[k] = row[k];
			}
			rest = wasm_v128_load(other);
		}
		// The bar is what a spot exceeds in 0.3% of frames. A change that happens once, however
		// long, does not set its own bar. Search all 16 spots at once, a bit at a time.
		v128_t bar = wasm_u8x16_splat(0);
		for (int bit = 128; bit; bit >>= 1) {
			v128_t next = wasm_v128_or(bar, wasm_u8x16_splat(bit));
			if (!wasm_v128_any_true(wasm_u8x16_le(next, rest))) continue;
			v128_t low = wasm_u16x8_splat(0), high = low;
			for (int i = first; i < last;) {
				v128_t n = wasm_u8x16_splat(0);
				for (int stop = i + 255 < last ? i + 255 : last; i < stop; i++)
					n = wasm_i8x16_sub(n, wasm_u8x16_ge(wasm_v128_load(rows + i * BLOCK + c), next));
				low = wasm_i16x8_add(low, wasm_u16x8_extend_low_u8x16(n));
				high = wasm_i16x8_add(high, wasm_u16x8_extend_high_u8x16(n));
			}
			v128_t most = wasm_u16x8_splat(rare);
			v128_t often = wasm_i8x16_narrow_i16x8(wasm_u16x8_gt(low, most), wasm_u16x8_gt(high, most));
			bar = wasm_v128_or(bar, wasm_v128_and(often, wasm_u8x16_splat(bit)));
		}
		u8 limit[16];
		wasm_v128_store(limit, wasm_u8x16_min(bar, rest));
		for (int k = 0; k < 16; k++) {
			int x = 6 + limit[k];
			usual[block * BLOCK + c + k] = 1.0 / x;
			x = x * 119 / 100;
			limit[k] = x < 255 ? x : 255;
		}
		v128_t most_usual = wasm_v128_load(limit);
		for (int i = first; i < last; i++)
			hit[i] |= wasm_v128_any_true(wasm_u8x16_gt(wasm_v128_load(rows + i * BLOCK + c), most_usual));
	}
}

// Score the marked moments between two frames by their four strongest spots: several must agree.
void EXPORT(score)(int count, int lag, int from, int to) {
	if (from < lag) from = lag;
	if (to > count - lag) to = count - lag;
	for (int i = from; i < to; i++) {
		if (!hit[i]) continue;
		hit[i] = 0;
		double top[4] = {0};
		v128_t least = wasm_f32x4_splat(0);
		for (int c = 0; c < CELLS; c += 16) {
			v128_t x = change(frames + i * CELLS + c, lag);
			if (!wasm_v128_any_true(x)) continue;
			v128_t a = wasm_u16x8_extend_low_u8x16(x), b = wasm_u16x8_extend_high_u8x16(x);
#define ABOVE(part, k) wasm_f32x4_ge(wasm_f32x4_mul(wasm_f32x4_convert_u32x4(part), wasm_v128_load(usual + c + k)), least)
			if (!wasm_v128_any_true(wasm_v128_or(
				wasm_v128_or(ABOVE(wasm_u32x4_extend_low_u16x8(a), 0), ABOVE(wasm_u32x4_extend_high_u16x8(a), 4)),
				wasm_v128_or(ABOVE(wasm_u32x4_extend_low_u16x8(b), 8), ABOVE(wasm_u32x4_extend_high_u16x8(b), 12))))) continue;
			u8 row[16];
			wasm_v128_store(row, x);
			for (int j = 0; j < 16; j++) {
				double value = row[j] * (double)usual[c + j];
				if (value <= top[0]) continue;
				int k = 0;
				for (; k < 3 && top[k + 1] < value; k++) top[k] = top[k + 1];
				top[k] = value;
			}
			least = wasm_f32x4_splat((float)top[0] * 0.999999f);
		}
		float mean = (top[0] + top[1] + top[2] + top[3]) / 4;
		if (mean > scores[i]) scores[i] = mean;
	}
}
