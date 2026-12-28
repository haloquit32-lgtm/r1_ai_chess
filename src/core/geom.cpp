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
    Quad dst = {Pt(0, 0), Pt((float)size, 0), Pt((float)size, (float)size), Pt(0, (float)size)};
    Homography H = Homography::from_points(dst, q);      // output pixel -> source pixel
    img::Image out(size, size, 3);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            Pt s = H.map(Pt((float)x + 0.5f, (float)y + 0.5f));
            float c[3];
            src.sample(s.x - 0.5f, s.y - 0.5f, c);
            uint8_t* o = out.at(x, y);
            o[0] = (uint8_t)std::lround(std::min(255.0f, std::max(0.0f, c[0])));
            o[1] = (uint8_t)std::lround(std::min(255.0f, std::max(0.0f, c[1])));
            o[2] = (uint8_t)std::lround(std::min(255.0f, std::max(0.0f, c[2])));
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
