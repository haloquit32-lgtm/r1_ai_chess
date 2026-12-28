#include "geom.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace geom {

Quad order_quad(const Quad& in) {
    // TL = min(x+y), BR = max(x+y), TR = min(y-x), BL = max(y-x)
    Quad q = in;
    int tl = 0, tr = 0, br = 0, bl = 0;
    for (int i = 1; i < 4; ++i) {
        if (q[i].x + q[i].y < q[tl].x + q[tl].y) tl = i;
        if (q[i].x + q[i].y > q[br].x + q[br].y) br = i;
        if (q[i].y - q[i].x < q[tr].y - q[tr].x) tr = i;
        if (q[i].y - q[i].x > q[bl].y - q[bl].x) bl = i;
    }
    return {q[tl], q[tr], q[br], q[bl]};
}

namespace {
bool solve8(double a[8][9], double x[8]) {
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        for (int r = col + 1; r < 8; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        if (std::fabs(a[piv][col]) < 1e-12) return false;
        if (piv != col) for (int c = col; c < 9; ++c) std::swap(a[col][c], a[piv][c]);
        for (int r = col + 1; r < 8; ++r) {
            double f = a[r][col] / a[col][col];
            for (int c = col; c < 9; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 7; r >= 0; --r) {
        double s = a[r][8];
        for (int c = r + 1; c < 8; ++c) s -= a[r][c] * x[c];
        x[r] = s / a[r][r];
    }
    return true;
}
}  // namespace

Homography Homography::from_points(const Quad& src, const Quad& dst) {
    // 4 point pairs -> 8 linear equations for h11..h32 (h33 = 1)
    double a[8][9] = {{0}};
    for (int i = 0; i < 4; ++i) {
        double x = src[i].x, y = src[i].y, u = dst[i].x, v = dst[i].y;
        double r1[9] = {x, y, 1, 0, 0, 0, -u * x, -u * y, u};
        double r2[9] = {0, 0, 0, x, y, 1, -v * x, -v * y, v};
        for (int c = 0; c < 9; ++c) { a[2 * i][c] = r1[c]; a[2 * i + 1][c] = r2[c]; }
    }
    double h[8];
    Homography H;
    if (!solve8(a, h)) return H;
    for (int i = 0; i < 8; ++i) H.m[i] = h[i];
    H.m[8] = 1.0;
    return H;
}

Pt Homography::map(const Pt& p) const {
    double x = p.x, y = p.y;
    double w = m[6] * x + m[7] * y + m[8];
    if (std::fabs(w) < 1e-12) w = 1e-12;
    return Pt((float)((m[0] * x + m[1] * y + m[2]) / w), (float)((m[3] * x + m[4] * y + m[5]) / w));
}

img::Image warp_quad(const img::Image& src, const Quad& quad, int size) {
    Quad q = order_quad(quad);
    img::Image out(size, size, 3);
    if (src.empty() || size <= 0) return out;
    const int W = src.w, H = src.h;
    const uint8_t* sp = src.data.data();
    uint8_t* op = out.data.data();
    const float fx0 = q[0].x, fx1 = q[1].x, fy0 = q[0].y, fy1 = q[2].y;
    const bool axis = std::fabs(q[0].y - q[1].y) <= 0.75f && std::fabs(q[3].y - q[2].y) <= 0.75f &&
                      std::fabs(q[0].x - q[3].x) <= 0.75f && std::fabs(q[1].x - q[2].x) <= 0.75f;
    if (axis) {
        // the usual chess-site layout: the board is axis-aligned -> separable bilinear scale
        std::vector<int> ix0(size), ix1(size), iy0(size), iy1(size);
        std::vector<float> tx(size), ty(size);
        const float sx = (fx1 - fx0) / size, sy = (fy1 - fy0) / size;
        for (int i = 0; i < size; ++i) {
            float v = fx0 + (i + 0.5f) * sx - 0.5f;
            v = v < 0 ? 0 : (v > W - 1 ? (float)(W - 1) : v);
            int a = (int)v;
            ix0[i] = a;
            ix1[i] = std::min(a + 1, W - 1);
            tx[i] = v - a;
            float u = fy0 + (i + 0.5f) * sy - 0.5f;
            u = u < 0 ? 0 : (u > H - 1 ? (float)(H - 1) : u);
            int b = (int)u;
            iy0[i] = b;
            iy1[i] = std::min(b + 1, H - 1);
            ty[i] = u - b;
        }
        for (int y = 0; y < size; ++y) {
            const uint8_t* r0 = sp + (size_t)iy0[y] * W * 3;
            const uint8_t* r1 = sp + (size_t)iy1[y] * W * 3;
            const float fy = ty[y], gy = 1.0f - fy;
            uint8_t* o = op + (size_t)y * size * 3;
            for (int x = 0; x < size; ++x) {
                const float fx = tx[x], gx = 1.0f - fx;
                const uint8_t* p00 = r0 + (size_t)ix0[x] * 3;
                const uint8_t* p10 = r0 + (size_t)ix1[x] * 3;
                const uint8_t* p01 = r1 + (size_t)ix0[x] * 3;
                const uint8_t* p11 = r1 + (size_t)ix1[x] * 3;
                for (int c = 0; c < 3; ++c) {
                    float top = p00[c] * gx + p10[c] * fx;
                    float bot = p01[c] * gx + p11[c] * fx;
                    float v = top * gy + bot * fy;
                    o[x * 3 + c] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : (int)(v + 0.5f)));
                }
            }
        }
        return out;
    }
    // general case: perspective homography, incremental numerators
    Quad dst = {Pt(0, 0), Pt((float)size, 0), Pt((float)size, (float)size), Pt(0, (float)size)};
    Homography Hm = Homography::from_points(dst, q);     // output pixel -> source pixel
    const double m0 = Hm.m[0], m1 = Hm.m[1], m2 = Hm.m[2], m3 = Hm.m[3], m4 = Hm.m[4], m5 = Hm.m[5],
                 m6 = Hm.m[6], m7 = Hm.m[7], m8 = Hm.m[8];
    for (int y = 0; y < size; ++y) {
        double yy = y + 0.5;
        double ax = m1 * yy + m2, ay = m4 * yy + m5, aw = m7 * yy + m8;
        uint8_t* o = op + (size_t)y * size * 3;
        for (int x = 0; x < size; ++x) {
            double xx = x + 0.5;
            double w = m6 * xx + aw;
            if (std::fabs(w) < 1e-12) w = 1e-12;
            double sx = (m0 * xx + ax) / w - 0.5;
            double sy = (m3 * xx + ay) / w - 0.5;
            sx = sx < 0 ? 0 : (sx > W - 1 ? W - 1 : sx);
            sy = sy < 0 ? 0 : (sy > H - 1 ? H - 1 : sy);
            int x0 = (int)sx, y0 = (int)sy;
            int x1 = x0 + 1 < W ? x0 + 1 : W - 1, y1 = y0 + 1 < H ? y0 + 1 : H - 1;
            float fx = (float)(sx - x0), fy = (float)(sy - y0), gx = 1 - fx, gy = 1 - fy;
            const uint8_t* p00 = sp + ((size_t)y0 * W + x0) * 3;
            const uint8_t* p10 = sp + ((size_t)y0 * W + x1) * 3;
            const uint8_t* p01 = sp + ((size_t)y1 * W + x0) * 3;
            const uint8_t* p11 = sp + ((size_t)y1 * W + x1) * 3;
            for (int c = 0; c < 3; ++c) {
                float top = p00[c] * gx + p10[c] * fx;
                float bot = p01[c] * gx + p11[c] * fx;
                float v = top * gy + bot * fy;
                o[x * 3 + c] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : (int)(v + 0.5f)));
            }
        }
    }
    return out;
}

void square_means(const img::Image& warped, float out[8][8][3]) {
    int cw = std::max(1, warped.w / 8), ch = std::max(1, warped.h / 8);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            double acc[3] = {0, 0, 0};
            int n = 0;
            for (int y = r * ch; y < (r + 1) * ch && y < warped.h; ++y)
                for (int x = c * cw; x < (c + 1) * cw && x < warped.w; ++x) {
                    const uint8_t* p = warped.at(x, y);
                    acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2];
                    ++n;
                }
            for (int k = 0; k < 3; ++k) out[r][c][k] = (float)(acc[k] / std::max(1, n));
        }
}

static float median_of(std::vector<float>& v) {
    if (v.empty()) return 0.f;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    float m = v[mid];
    if (v.size() % 2 == 0) {
        float lo = *std::max_element(v.begin(), v.begin() + mid);
        m = 0.5f * (m + lo);
    }
    return m;
}

void cell_colours(const img::Image& warped, float out[8][8][3]) {
    int ch = std::max(1, warped.h / 8), cw = std::max(1, warped.w / 8);
    int b = std::max(1, (int)std::lround(std::min(ch, cw) * 0.10));
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            std::vector<float> chans[3];
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x) {
                    bool ring = y < b || y >= ch - b || x < b || x >= cw - b;
                    if (!ring) continue;
                    const uint8_t* p = warped.at(std::min(warped.w - 1, c * cw + x), std::min(warped.h - 1, r * ch + y));
                    for (int k = 0; k < 3; ++k) chans[k].push_back(p[k]);
                }
            for (int k = 0; k < 3; ++k) out[r][c][k] = median_of(chans[k]);
        }
}

float checkerboard_score(const img::Image& warped_in) {
    if (warped_in.empty()) return 0.0f;
    img::Image small = (warped_in.w > 200) ? img::resize(warped_in, 200, 200) : warped_in;
    float cols[8][8][3];
    cell_colours(small, cols);
    float lum[8][8];
    float lo = 1e9f, hi = -1e9f;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            lum[r][c] = (cols[r][c][0] + cols[r][c][1] + cols[r][c][2]) / 3.0f;
            lo = std::min(lo, lum[r][c]);
            hi = std::max(hi, lum[r][c]);
        }
    if (hi - lo < 6.0f) return 0.0f;
    float c0 = lo, c1 = hi;
    for (int it = 0; it < 6; ++it) {
        float thr = (c0 + c1) / 2;
        double s0 = 0, s1 = 0; int n0 = 0, n1 = 0;
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) {
                if (lum[r][c] > thr) { s1 += lum[r][c]; ++n1; }
                else { s0 += lum[r][c]; ++n0; }
            }
        if (!n0 || !n1) break;
        c0 = (float)(s0 / n0); c1 = (float)(s1 / n1);
    }
    float thr = (c0 + c1) / 2;
    int agree = 0;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            int lab = lum[r][c] > thr ? 1 : 0;
            int parity = (r + c) % 2;
            if (lab == parity) ++agree;
        }
    float a = agree / 64.0f;
    return std::max(a, 1.0f - a);
}

}  // namespace geom
