// image.hpp — minimal BGR image (uint8) with the few sampling helpers the C++ build needs.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace img {

struct Image {
    int w = 0, h = 0, ch = 3;
    std::vector<uint8_t> data;

    Image() = default;
    Image(int width, int height, int channels = 3, uint8_t fill = 0)
        : w(width), h(height), ch(channels), data((size_t)width * height * channels, fill) {}

    uint8_t* at(int x, int y) { return &data[((size_t)y * w + x) * ch]; }
    const uint8_t* at(int x, int y) const { return &data[((size_t)y * w + x) * ch]; }
    bool empty() const { return w <= 0 || h <= 0 || data.empty(); }

    // bilinear sample; out-of-range -> nearest border
    void sample(float x, float y, float out[3]) const {
        if (x < 0) x = 0;
        if (y < 0) y = 0;
        if (x > w - 1) x = (float)(w - 1);
        if (y > h - 1) y = (float)(h - 1);
        int x0 = (int)x, y0 = (int)y;
        int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        float fx = x - x0, fy = y - y0;
        const uint8_t* p00 = at(x0, y0);
        const uint8_t* p10 = at(x1, y0);
        const uint8_t* p01 = at(x0, y1);
        const uint8_t* p11 = at(x1, y1);
        for (int c = 0; c < 3; ++c) {
            float top = p00[c] * (1 - fx) + p10[c] * fx;
            float bot = p01[c] * (1 - fx) + p11[c] * fx;
            out[c] = top * (1 - fy) + bot * fy;
        }
    }
};

// Ground-truth box-filter resize (like INTER_AREA for downscaling, bilinear for upscaling).
inline Image resize(const Image& src, int nw, int nh) {
    Image dst(nw, nh, src.ch);
    if (src.empty() || nw <= 0 || nh <= 0 || src.ch != 3) return dst;
    std::vector<float> sx(nw + 1), sy(nh + 1);
    for (int i = 0; i <= nw; ++i) sx[i] = (float)i * src.w / nw;
    for (int j = 0; j <= nh; ++j) sy[j] = (float)j * src.h / nh;
    for (int y = 0; y < nh; ++y) {
        int y0 = (int)std::floor(sy[y]), y1 = std::max(y0 + 1, (int)std::ceil(sy[y + 1]));
        y1 = std::min(y1, src.h);
        for (int x = 0; x < nw; ++x) {
            int x0 = (int)std::floor(sx[x]), x1 = std::max(x0 + 1, (int)std::ceil(sx[x + 1]));
            x1 = std::min(x1, src.w);
            double acc[3] = {0, 0, 0};
            int n = 0;
            for (int yy = y0; yy < y1; ++yy)
                for (int xx = x0; xx < x1; ++xx) {
                    const uint8_t* p = src.at(xx, yy);
                    acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2];
                    ++n;
                }
            if (!n) n = 1;
            uint8_t* q = dst.at(x, y);
            for (int c = 0; c < 3; ++c) q[c] = (uint8_t)std::lround(acc[c] / n);
        }
    }
    return dst;
}

inline float luma(const uint8_t* p) { return 0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2]; }

}  // namespace img
