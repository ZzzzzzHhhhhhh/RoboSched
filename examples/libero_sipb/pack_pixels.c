/* Byte-to-patch packing for still RGB streams, using 16-bit patterns supplied by the caller.
 * The table is channel-major. The output is ordered as
 * [image, tile_y, tile_x, within_y, within_x, channel, time, row, column].
 * Integer copies only. We perform no floating-point conversions in this file.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

int pack_pixels(const uint8_t *src, size_t src_bytes, const uint16_t *palette,
                size_t palette_bytes, uint16_t *output, size_t output_bytes,
                int n, int h, int w, int p, int m, int repeats) {
    if (!src || !palette || !output || n < 1 || n > 32 ||
        p < 1 || p > 32 || m < 1 || m > 8 || repeats < 1 || repeats > 4 ||
        h < 1 || h > 512 || w < 1 || w > 512 || h % (p*m) || w % (p*m) ||
        src_bytes != (size_t)n*3*h*w || palette_bytes != 3*256*sizeof(uint16_t) ||
        output_bytes != src_bytes*repeats*sizeof(uint16_t)) {
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        for (int y = 0; y < h; y += p*m) {
            for (int x = 0; x < w; x += p*m) {
                for (int dy = 0; dy < m; ++dy) {
                    for (int dx = 0; dx < m; ++dx) {
                        for (int c = 0; c < 3; ++c) {
                            const uint8_t *row = src + (((i*3+c)*h+y+dy*p)*w+x+dx*p);
                            const uint16_t *table = palette + c*256;
                            uint16_t *first = output;
                            for (int r = 0; r < p; ++r) {
                                for (int k = 0; k < p; ++k) {
                                    *output++ = table[row[r*w+k]];
                                }
                            }
                            for (int t = 1; t < repeats; ++t) {
                                memcpy(output, first, p*p*sizeof(uint16_t));
                                output += p*p;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}
