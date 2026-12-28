// boardfind.cpp — the v3.6 board detector, ported to plain C++ (no OpenCV):
//   _quad_candidates: Canny(30,90 / 60,160) + dilate + contours -> approx 4-gons,
//                     plus bright/dark region quads (threshold 80/125) with their
//                     bounding box and min-area rectangle
//   find_board:       score every candidate on a 200x200 warp (checkerboard_score),
//                     refine the best with coordinate descent on the 4 edges using
//                     _grid_metric + a sub-pixel parabola finish, else centred square.
#include "boardfind.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace vision {

namespace {

constexpr int WARP_PX = 800;
constexpr int SCREEN_PX = 200;   // candidate quads are compared on a 200x200 warp
constexpr int REFINE_PX = 200;   // the grid is warped to 200x200 while refining

struct P2 {
    float x = 0, y = 0;
};

struct Gray {
    int w = 0, h = 0;
    std::vector<float> v;
    float at(int x, int y) const { return v[(size_t)y * w + x]; }
    float clamped(int x, int y) const {
        x = x < 0 ? 0 : (x >= w ? w - 1 : x);
        y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return v[(size_t)y * w + x];
    }
};

Gray to_gray(const img::Image& im) {
    Gray g;
    g.w = im.w;
    g.h = im.h;
    const size_t n = (size_t)im.w * im.h;
    g.v.resize(n);
    const uint8_t* p = im.data.data();
    float* o = g.v.data();
    for (size_t i = 0; i < n; ++i, p += 3)
        o[i] = (float)((p[0] * 299u + p[1] * 587u + p[2] * 114u) / 1000u);
    return g;
}

// cv2.GaussianBlur(gray, (5,5), 0): sigma 1.1, separable, border clamped
Gray blur5(const Gray& s) {
    static const float k[5] = {0.07077f, 0.24446f, 0.36954f, 0.24446f, 0.07077f};
    const int W = s.w, H = s.h;
    Gray t, o;
    t.w = o.w = W;
    t.h = o.h = H;
    t.v.resize(s.v.size());
    o.v.resize(s.v.size());
    for (int y = 0; y < H; ++y) {
        const float* r = &s.v[(size_t)y * W];
        float* d = &t.v[(size_t)y * W];
        for (int x = 0; x < W; ++x) {
            float a = 0;
            if (x >= 2 && x + 2 < W) {
                a = k[0] * r[x - 2] + k[1] * r[x - 1] + k[2] * r[x] + k[3] * r[x + 1] + k[4] * r[x + 2];
            } else {
                for (int i = -2; i <= 2; ++i) a += k[i + 2] * s.clamped(x + i, y);
            }
            d[x] = a;
        }
    }
    for (int y = 0; y < H; ++y) {
        float* d = &o.v[(size_t)y * W];
        const float* rm2 = y >= 2 ? &t.v[(size_t)(y - 2) * W] : nullptr;
        const float* rm1 = y >= 1 ? &t.v[(size_t)(y - 1) * W] : nullptr;
        const float* r0 = &t.v[(size_t)y * W];
        const float* rp1 = y + 1 < H ? &t.v[(size_t)(y + 1) * W] : nullptr;
        const float* rp2 = y + 2 < H ? &t.v[(size_t)(y + 2) * W] : nullptr;
        if (rm2 && rm1 && rp1 && rp2) {
            for (int x = 0; x < W; ++x)
                d[x] = k[0] * rm2[x] + k[1] * rm1[x] + k[2] * r0[x] + k[3] * rp1[x] + k[4] * rp2[x];
        } else {
            for (int x = 0; x < W; ++x) {
                float a = 0;
                for (int i = -2; i <= 2; ++i) a += k[i + 2] * t.clamped(x, y + i);
                d[x] = a;
            }
        }
    }
    return o;
}

// Canny: Sobel 3x3 -> non-maximum suppression -> hysteresis. Returns 0/1 edges.
struct Scratch {
    std::vector<float> mag;
    std::vector<uint8_t> dir, nms, out, seen, mask, tmp;
    std::vector<int> stack, line, acc;
    void ensure(size_t n) {
        if (mag.size() < n) {
            mag.resize(n); dir.resize(n); nms.resize(n); out.resize(n); seen.resize(n);
        }
    }
};

std::vector<uint8_t> canny(const Gray& g, float low, float high, Scratch& sc) {
    const int W = g.w, H = g.h;
    const size_t N = (size_t)W * H;
    sc.ensure(N);
    // interior is fully overwritten below; only the 1-px border ring around it must be zero
    for (int x = 0; x < W; ++x) {
        sc.mag[x] = 0.f; sc.mag[(size_t)(H - 1) * W + x] = 0.f;
        sc.dir[x] = 0; sc.dir[(size_t)(H - 1) * W + x] = 0;
        sc.nms[x] = 0; sc.nms[(size_t)(H - 1) * W + x] = 0;
    }
    for (int y = 0; y < H; ++y) {
        size_t a = (size_t)y * W, b = a + W - 1;
        sc.mag[a] = sc.mag[b] = 0.f;
        sc.dir[a] = sc.dir[b] = 0;
        sc.nms[a] = sc.nms[b] = 0;
    }
    for (int y = 1; y + 1 < H; ++y) {
        const float* r0 = &g.v[(size_t)(y - 1) * W];
        const float* r1 = &g.v[(size_t)y * W];
        const float* r2 = &g.v[(size_t)(y + 1) * W];
        for (int x = 1; x + 1 < W; ++x) {
            float sx = -r0[x - 1] + r0[x + 1] - 2 * r1[x - 1] + 2 * r1[x + 1] - r2[x - 1] + r2[x + 1];
            float sy = -r0[x - 1] - 2 * r0[x] - r0[x + 1] + r2[x - 1] + 2 * r2[x] + r2[x + 1];
            size_t i = (size_t)y * W + x;
            sc.mag[i] = sx * sx + sy * sy;              // squared: comparisons are monotonic
            float ax = std::fabs(sx), ay = std::fabs(sy);
            uint8_t d;
            if (ax >= 2.414f * ay) d = 0;               // horizontal neighbours
            else if (ay >= 2.414f * ax) d = 1;          // vertical neighbours
            else d = (sx * sy > 0) ? 2 : 3;             // the two diagonals
            sc.dir[i] = d;
        }
    }
    const float low2 = low * low, high2 = high * high;
    for (int y = 1; y + 1 < H; ++y) {
        for (int x = 1; x + 1 < W; ++x) {
            size_t i = (size_t)y * W + x;
            float m = sc.mag[i];
            if (m <= low2) continue;
            float m1, m2;
            switch (sc.dir[i]) {
                case 0: m1 = sc.mag[i - 1]; m2 = sc.mag[i + 1]; break;
                case 1: m1 = sc.mag[i - W]; m2 = sc.mag[i + W]; break;
                case 2: m1 = sc.mag[i + W + 1]; m2 = sc.mag[i - W - 1]; break;
                default: m1 = sc.mag[i + W - 1]; m2 = sc.mag[i - W + 1]; break;
            }
            if (m >= m1 && m >= m2) sc.nms[i] = 1;
        }
    }
    std::fill(sc.out.begin(), sc.out.begin() + N, (uint8_t)0);
    sc.stack.clear();
    for (int y = 1; y + 1 < H; ++y)
        for (int x = 1; x + 1 < W; ++x) {
            size_t i = (size_t)y * W + x;
            if (sc.nms[i] && sc.mag[i] >= high2) {
                sc.out[i] = 1;
                sc.stack.push_back((y << 16) | x);
            }
        }
    while (!sc.stack.empty()) {
        int code = sc.stack.back();
        sc.stack.pop_back();
        int x = code & 0xFFFF, y = code >> 16;
        const int ya = y > 0 ? y - 1 : 0, yb = y + 1 < H ? y + 1 : H - 1;
        const int xa = x > 0 ? x - 1 : 0, xb = x + 1 < W ? x + 1 : W - 1;
        for (int ny = ya; ny <= yb; ++ny) {
            const size_t row = (size_t)ny * W;
            for (int nx = xa; nx <= xb; ++nx) {
                size_t j = row + nx;
                if (!sc.out[j] && sc.nms[j] && sc.mag[j] >= low2) {
                    sc.out[j] = 1;
                    sc.stack.push_back((ny << 16) | nx);
                }
            }
        }
    }
    return std::vector<uint8_t>(sc.out.begin(), sc.out.begin() + N);
}

void dilate3(std::vector<uint8_t>& m, int W, int H, int iters, Scratch& sc) {
    const size_t n = m.size();
    if (sc.tmp.size() < n) sc.tmp.resize(n);
    std::vector<uint8_t>& t = sc.tmp;
    for (int it = 0; it < iters; ++it) {
        for (int y = 0; y < H; ++y) {                 // horizontal
            const uint8_t* r = &m[(size_t)y * W];
            uint8_t* o = &t[(size_t)y * W];
            for (int x = 0; x < W; ++x) {
                uint8_t v = r[x];
                if (x > 0) v |= r[x - 1];
                if (x + 1 < W) v |= r[x + 1];
                o[x] = v;
            }
        }
        for (int y = 0; y < H; ++y) {                 // vertical
            uint8_t* o = &m[(size_t)y * W];
            const uint8_t* r = &t[(size_t)y * W];
            const uint8_t* up = y > 0 ? &t[(size_t)(y - 1) * W] : nullptr;
            const uint8_t* dn = y + 1 < H ? &t[(size_t)(y + 1) * W] : nullptr;
            for (int x = 0; x < W; ++x) {
                uint8_t v = r[x];
                if (up) v |= up[x];
                if (dn) v |= dn[x];
                o[x] = v;
            }
        }
    }
}

// 5x5 box dilate / erode (cv2.morphologyEx with np.ones((5,5))): horizontal prefix sums
// per row, vertical sliding window per row (both passes walk memory sequentially).
void box5(std::vector<uint8_t>& m, int W, int H, bool dilate, Scratch& sc) {
    const size_t n = (size_t)W * H;
    if (sc.tmp.size() < n) sc.tmp.resize(n);
    if ((int)sc.line.size() < W + 1) sc.line.assign(W + 1, 0);
    if ((int)sc.acc.size() < W) sc.acc.assign(W, 0);
    int* line = sc.line.data();
    int* acc = sc.acc.data();
    uint8_t* tmp = sc.tmp.data();
    uint8_t* src = m.data();
    for (int y = 0; y < H; ++y) {
        const uint8_t* r = src + (size_t)y * W;
        uint8_t* o = tmp + (size_t)y * W;
        line[0] = 0;
        for (int x = 0; x < W; ++x) line[x + 1] = line[x] + r[x];
        for (int x = 0; x < W; ++x) {
            int x0 = x > 2 ? x - 2 : 0;
            int x1 = x + 3 < W ? x + 3 : W;
            int cnt = line[x1] - line[x0];
            o[x] = (uint8_t)(dilate ? (cnt > 0) : (cnt == x1 - x0));
        }
    }
    std::fill(acc, acc + W, 0);
    int top = 0, bot = -1;
    for (int y = 0; y < H; ++y) {
        const int y0 = y > 2 ? y - 2 : 0;
        const int y1 = y + 3 < H ? y + 3 : H;
        while (bot + 1 < y1) {
            ++bot;
            const uint8_t* r = tmp + (size_t)bot * W;
            for (int x = 0; x < W; ++x) acc[x] += r[x];
        }
        while (top < y0) {
            const uint8_t* r = tmp + (size_t)top * W;
            for (int x = 0; x < W; ++x) acc[x] -= r[x];
            ++top;
        }
        uint8_t* o = src + (size_t)y * W;
        const int rows = y1 - y0;
        if (dilate) {
            for (int x = 0; x < W; ++x) o[x] = (uint8_t)(acc[x] > 0);
        } else {
            for (int x = 0; x < W; ++x) o[x] = (uint8_t)(acc[x] == rows);
        }
    }
}

struct Comp {
    int count = 0;
    int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
    std::vector<P2> pts;        // leftmost / rightmost pixel of every row (same convex hull)
};

// 8-connected components; `keep_pixels` stores the row extremes (needed for the hull).
// Scanline flood fill: whole horizontal runs are marked at once, so a dense mask costs
// one pass over its rows instead of nine neighbour checks per pixel.
std::vector<Comp> components(const std::vector<uint8_t>& m, int W, int H, bool keep_pixels,
                             Scratch& sc) {
    std::vector<Comp> out;
    const size_t n = (size_t)W * H;
    sc.ensure(n);
    std::fill(sc.seen.begin(), sc.seen.begin() + n, (uint8_t)0);
    uint8_t* seen = sc.seen.data();
    const uint8_t* mp = m.data();
    std::vector<int> stack;
    std::vector<int> row_min((size_t)H), row_max((size_t)H, -1), rows;
    for (int y0 = 0; y0 < H; ++y0) {
        const size_t row0 = (size_t)y0 * W;
        for (int x0 = 0; x0 < W; ++x0) {
            if (!mp[row0 + x0] || seen[row0 + x0]) continue;
            Comp c;
            c.x0 = c.y0 = 1 << 30;
            c.x1 = c.y1 = -1;
            rows.clear();
            stack.clear();
            stack.push_back((y0 << 16) | x0);
            while (!stack.empty()) {
                int code = stack.back();
                stack.pop_back();
                int x = code & 0xFFFF, y = code >> 16;
                size_t row = (size_t)y * W;
                if (!mp[row + x] || seen[row + x]) continue;
                int lx = x, rx = x;
                while (lx > 0 && mp[row + lx - 1] && !seen[row + lx - 1]) --lx;
                while (rx + 1 < W && mp[row + rx + 1] && !seen[row + rx + 1]) ++rx;
                const int len = rx - lx + 1;
                c.count += len;
                if (lx < c.x0) c.x0 = lx;
                if (rx > c.x1) c.x1 = rx;
                if (y < c.y0) c.y0 = y;
                if (y > c.y1) c.y1 = y;
                for (int i = lx; i <= rx; ++i) seen[row + i] = 1;
                if (keep_pixels) {
                    if (row_max[y] < 0) {
                        row_min[y] = lx;
                        row_max[y] = rx;
                        rows.push_back(y);
                    } else {
                        if (lx < row_min[y]) row_min[y] = lx;
                        if (rx > row_max[y]) row_max[y] = rx;
                    }
                }
                // 8-connectivity: one column past both ends of the run, so a diagonal-only
                // neighbour (the corner of the next square) starts a seed too
                const int sx0 = lx > 0 ? lx - 1 : 0;
                const int sx1 = rx + 1 < W ? rx + 1 : W - 1;
                for (int ny = y - 1; ny <= y + 1; ny += 2) {
                    if (ny < 0 || ny >= H) continue;
                    const size_t nrow = (size_t)ny * W;
                    bool in_run = false;
                    for (int i = sx0; i <= sx1; ++i) {
                        bool on = mp[nrow + i] && !seen[nrow + i];
                        if (on && !in_run) stack.push_back((ny << 16) | i);
                        in_run = on;
                    }
                }
            }
            if (keep_pixels) {
                c.pts.reserve(rows.size() * 2);
                for (int y : rows) {
                    c.pts.push_back(P2{(float)row_min[y], (float)y});
                    if (row_max[y] != row_min[y]) c.pts.push_back(P2{(float)row_max[y], (float)y});
                    row_max[y] = -1;
                }
            }
            out.push_back(std::move(c));
        }
    }
    return out;
}

float cross(const P2& o, const P2& a, const P2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

std::vector<P2> convex_hull(std::vector<P2> pts) {
    std::sort(pts.begin(), pts.end(), [](const P2& a, const P2& b) {
        return a.x != b.x ? a.x < b.x : a.y < b.y;
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const P2& a, const P2& b) {
                  return a.x == b.x && a.y == b.y;
              }),
              pts.end());
    if (pts.size() <= 2) return pts;
    std::vector<P2> h(2 * pts.size());
    int k = 0;
    for (const P2& p : pts) {
        while (k >= 2 && cross(h[k - 2], h[k - 1], p) <= 0) --k;
        h[k++] = p;
    }
    for (int i = (int)pts.size() - 2, t = k + 1; i >= 0; --i) {
        while (k >= t && cross(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
        h[k++] = pts[i];
    }
    h.resize(k - 1);
    return h;
}

float poly_len(const std::vector<P2>& p) {
    float s = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const P2& a = p[i];
        const P2& b = p[(i + 1) % p.size()];
        s += std::hypot(b.x - a.x, b.y - a.y);
    }
    return s;
}

float poly_area(const std::vector<P2>& p) {
    double a = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const P2& u = p[i];
        const P2& v = p[(i + 1) % p.size()];
        a += (double)u.x * v.y - (double)v.x * u.y;
    }
    return (float)(std::fabs(a) * 0.5);
}

float seg_dist(const P2& p, const P2& a, const P2& b) {
    float dx = b.x - a.x, dy = b.y - a.y;
    float l2 = dx * dx + dy * dy;
    if (l2 <= 1e-12f) return std::hypot(p.x - a.x, p.y - a.y);
    float t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2;
    t = std::max(0.f, std::min(1.f, t));
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

void dp_rec(const std::vector<P2>& p, int i0, int i1, float eps, std::vector<int>& out) {
    float maxd = 0;
    int idx = -1;
    for (int i = i0 + 1; i < i1; ++i) {
        float d = seg_dist(p[i], p[i0], p[i1]);
        if (d > maxd) {
            maxd = d;
            idx = i;
        }
    }
    if (idx >= 0 && maxd > eps) {
        dp_rec(p, i0, idx, eps, out);
        out.push_back(idx);
        dp_rec(p, idx, i1, eps, out);
    }
}

std::vector<P2> dp_chain(const std::vector<P2>& p, float eps) {
    if (p.size() < 3) return p;
    std::vector<int> keep{0};
    dp_rec(p, 0, (int)p.size() - 1, eps, keep);
    keep.push_back((int)p.size() - 1);
    std::vector<P2> out;
    out.reserve(keep.size());
    for (int i : keep) out.push_back(p[i]);
    return out;
}

// cv2.approxPolyDP for a closed polygon
std::vector<P2> approx_closed(const std::vector<P2>& poly, float eps) {
    int n = (int)poly.size();
    if (n < 4) return poly;
    int A = 0;
    float best = -1;
    for (int i = 0; i < n; ++i) {
        float d = std::hypot(poly[i].x - poly[0].x, poly[i].y - poly[0].y);
        if (d > best) { best = d; A = i; }
    }
    int B = 0;
    best = -1;
    for (int i = 0; i < n; ++i) {
        float d = std::hypot(poly[i].x - poly[A].x, poly[i].y - poly[A].y);
        if (d > best) { best = d; B = i; }
    }
    std::vector<P2> c1, c2;
    for (int i = A;; i = (i + 1) % n) {
        c1.push_back(poly[i]);
        if (i == B) break;
    }
    for (int i = B;; i = (i + 1) % n) {
        c2.push_back(poly[i]);
        if (i == A) break;
    }
    std::vector<P2> r1 = dp_chain(c1, eps), r2 = dp_chain(c2, eps);
    r1.pop_back();
    r2.pop_back();
    r1.insert(r1.end(), r2.begin(), r2.end());
    return r1;
}

// cv2.minAreaRect: minimum-area rectangle around a point set (rotating calipers on the hull)
bool min_area_rect(const std::vector<P2>& pts, std::array<P2, 4>& out) {
    std::vector<P2> hull = convex_hull(pts);
    if (hull.size() < 3) return false;
    float best_area = 1e30f;
    float bu = 0, bv = 0, bp0 = 0, bp1 = 0, bq0 = 0, bq1 = 0;
    for (size_t i = 0; i < hull.size(); ++i) {
        const P2& a = hull[i];
        const P2& b = hull[(i + 1) % hull.size()];
        float dx = b.x - a.x, dy = b.y - a.y;
        float len = std::hypot(dx, dy);
        if (len < 1e-6f) continue;
        float ux = dx / len, uy = dy / len;
        float vx = -uy, vy = ux;
        float p0 = 1e30f, p1 = -1e30f, q0 = 1e30f, q1 = -1e30f;
        for (const P2& p : hull) {
            float pp = p.x * ux + p.y * uy;
            float qq = p.x * vx + p.y * vy;
            p0 = std::min(p0, pp); p1 = std::max(p1, pp);
            q0 = std::min(q0, qq); q1 = std::max(q1, qq);
        }
        float area = (p1 - p0) * (q1 - q0);
        if (area < best_area) {
            best_area = area;
            bu = ux; bv = uy;
            bp0 = p0; bp1 = p1; bq0 = q0; bq1 = q1;
        }
    }
    if (best_area > 1e29f) return false;
    // the rectangle axes: u = (bu, bv), v = (-bv, bu)
    auto pt = [&](float pp, float qq) {
        return P2{pp * bu - qq * bv, pp * bv + qq * bu};
    };
    out = {pt(bp0, bq0), pt(bp1, bq0), pt(bp1, bq1), pt(bp0, bq1)};
    return true;
}

geom::Quad order_quad_pts(const std::array<P2, 4>& c) {
    geom::Quad q;
    for (int i = 0; i < 4; ++i) q[i] = geom::Pt(c[i].x, c[i].y);
    return geom::order_quad(q);
}

// ---- candidate quads --------------------------------------------------------

void add_mask_quads(const Gray& g, std::vector<std::array<P2, 4>>& out, Scratch& sc) {
    const int W = g.w, H = g.h;
    const float side_min = 0.06f * (float)std::min(W, H);
    for (int thr : {80, 125}) {
        for (int dir = 0; dir < 2; ++dir) {
            const size_t n = (size_t)W * H;
            if (sc.mask.size() < n) sc.mask.resize(n);
            uint8_t* mp = sc.mask.data();
            const float* gv = g.v.data();
            if (dir == 0) {
                for (size_t i = 0; i < n; ++i) mp[i] = (uint8_t)(gv[i] > thr);
            } else {
                for (size_t i = 0; i < n; ++i) mp[i] = (uint8_t)(gv[i] < thr);
            }
            box5(sc.mask, W, H, true, sc);      // MORPH_CLOSE = dilate then erode, 5x5
            box5(sc.mask, W, H, false, sc);
            std::vector<Comp> comps = components(sc.mask, W, H, true, sc);
            std::sort(comps.begin(), comps.end(), [](const Comp& a, const Comp& b) {
                return a.count > b.count;
            });
            for (size_t k = 0; k < comps.size() && k < 4; ++k) {
                const Comp& c = comps[k];
                int ww = c.x1 - c.x0 + 1, hh = c.y1 - c.y0 + 1;
                if ((float)std::min(ww, hh) < side_min) continue;
                float ratio = (float)ww / (float)std::max(1, hh);
                if (ratio < 0.80f || ratio > 1.25f) continue;
                out.push_back({P2{(float)c.x0, (float)c.y0}, P2{(float)(c.x1 + 1), (float)c.y0},
                               P2{(float)(c.x1 + 1), (float)(c.y1 + 1)}, P2{(float)c.x0, (float)(c.y1 + 1)}});
                // rotated min-area rectangle around the component (row extremes = same hull)
                std::array<P2, 4> rect;
                if (c.pts.size() >= 3 && min_area_rect(c.pts, rect)) out.push_back(rect);
            }
        }
    }
}

void add_contour_quads(const Gray& blurred, std::vector<std::array<P2, 4>>& out, Scratch& sc) {
    const int W = blurred.w, H = blurred.h;
    const float min_area = 0.0015f * (float)W * (float)H;
    for (float hi : {90.f, 160.f}) {
        float lo = hi < 100.f ? 30.f : 60.f;
        std::vector<uint8_t> e = canny(blurred, lo, hi, sc);
        dilate3(e, W, H, 2, sc);
        std::vector<Comp> comps = components(e, W, H, true, sc);
        std::sort(comps.begin(), comps.end(), [](const Comp& a, const Comp& b) {
            return a.count > b.count;
        });
        for (size_t k = 0; k < comps.size() && k < 40; ++k) {
            const Comp& c = comps[k];
            std::vector<P2> hull = convex_hull(c.pts);
            if (hull.size() < 4) continue;
            if (poly_area(hull) < min_area) continue;
            float peri = poly_len(hull);
            for (float eps : {0.02f, 0.04f, 0.06f}) {
                std::vector<P2> ap = approx_closed(hull, eps * peri);
                if (ap.size() == 4) {
                    out.push_back({ap[0], ap[1], ap[2], ap[3]});
                    break;
                }
            }
        }
    }
}

// ---- grid metric + refinement (v3.6 _grid_metric / _refine_quad) -------------

// Bilinear warp of the gray image into a size x size square (inlined, float math).
// The refined quad is axis-aligned -> separable scale (the common case, ~10x faster).
std::vector<float> warp_gray(const Gray& g, const geom::Quad& quad, int size) {
    const int W = g.w, H = g.h;
    std::vector<float> out((size_t)size * size);
    if (std::fabs(quad[0].y - quad[1].y) <= 0.75f && std::fabs(quad[3].y - quad[2].y) <= 0.75f &&
        std::fabs(quad[0].x - quad[3].x) <= 0.75f && std::fabs(quad[1].x - quad[2].x) <= 0.75f) {
        const float x0 = (quad[0].x + quad[3].x) * 0.5f, x1 = (quad[1].x + quad[2].x) * 0.5f;
        const float y0 = (quad[0].y + quad[1].y) * 0.5f, y1 = (quad[3].y + quad[2].y) * 0.5f;
        std::vector<int> ix0(size), ix1(size), iy0(size), iy1(size);
        std::vector<float> tx(size), ty(size);
        const float sx = (x1 - x0) / size, sy = (y1 - y0) / size;
        for (int i = 0; i < size; ++i) {
            float v = x0 + (i + 0.5f) * sx - 0.5f;
            v = v < 0 ? 0 : (v > W - 1 ? (float)(W - 1) : v);
            int a = (int)v;
            ix0[i] = a;
            ix1[i] = a + 1 < W ? a + 1 : W - 1;
            tx[i] = v - a;
            float u = y0 + (i + 0.5f) * sy - 0.5f;
            u = u < 0 ? 0 : (u > H - 1 ? (float)(H - 1) : u);
            int b = (int)u;
            iy0[i] = b;
            iy1[i] = b + 1 < H ? b + 1 : H - 1;
            ty[i] = u - b;
        }
        for (int y = 0; y < size; ++y) {
            const float* r0 = &g.v[(size_t)iy0[y] * W];
            const float* r1 = &g.v[(size_t)iy1[y] * W];
            const float fy = ty[y], gy = 1 - fy;
            float* o = &out[(size_t)y * size];
            for (int x = 0; x < size; ++x) {
                const float fx = tx[x], gx = 1 - fx;
                float a = r0[ix0[x]] * gx + r0[ix1[x]] * fx;
                float b = r1[ix0[x]] * gx + r1[ix1[x]] * fx;
                o[x] = a * gy + b * fy;
            }
        }
        return out;
    }
    geom::Quad dst = {geom::Pt(0, 0), geom::Pt((float)size, 0), geom::Pt((float)size, (float)size),
                      geom::Pt(0, (float)size)};
    geom::Homography Hm = geom::Homography::from_points(dst, geom::order_quad(quad));
    const float m0 = (float)Hm.m[0], m1 = (float)Hm.m[1], m2 = (float)Hm.m[2], m3 = (float)Hm.m[3],
                m4 = (float)Hm.m[4], m5 = (float)Hm.m[5], m6 = (float)Hm.m[6], m7 = (float)Hm.m[7],
                m8 = (float)Hm.m[8];
    for (int y = 0; y < size; ++y) {
        float yy = (float)y + 0.5f;
        float ax = m1 * yy + m2, ay = m4 * yy + m5, aw = m7 * yy + m8;
        float* o = &out[(size_t)y * size];
        for (int x = 0; x < size; ++x) {
            float xx = (float)x + 0.5f;
            float w = m6 * xx + aw;
            if (std::fabs(w) < 1e-9f) w = 1e-9f;
            float sx = (m0 * xx + ax) / w - 0.5f;
            float sy = (m3 * xx + ay) / w - 0.5f;
            int px = (int)std::floor(sx), py = (int)std::floor(sy);
            float fx = sx - px, fy = sy - py;
            float a = g.clamped(px, py) * (1 - fx) + g.clamped(px + 1, py) * fx;
            float b = g.clamped(px, py + 1) * (1 - fx) + g.clamped(px + 1, py + 1) * fx;
            o[x] = a * (1 - fy) + b * fy;
        }
    }
    return out;
}

geom::Quad axis_quad(float a, float b, float c, float d) {
    return {geom::Pt(a, c), geom::Pt(b, c), geom::Pt(b, d), geom::Pt(a, d)};
}

// Mean contrast across the 14 inner grid lines: maximal when the edges sit on the grid.
float grid_metric(const Gray& g, const geom::Quad& quad) {
    const int S = REFINE_PX, C = S / 8;               // 200 px, 25 px cells
    std::vector<float> w = warp_gray(g, quad, S);
    const int off = std::max(1, (int)std::lround(C * 0.12));
    const int pad = off;
    auto cell_mean = [&](int r, int c, int y0, int y1, int x0, int x1) {
        double acc = 0;
        int n = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                acc += w[(size_t)(r * C + y) * S + (c * C + x)];
                ++n;
            }
        return n ? (float)(acc / n) : 0.f;
    };
    // left/right strips of every cell (rows pad..C-pad), top/bottom strips (cols pad..C-pad)
    float left[8][8], right[8][8], top[8][8], bottom[8][8];
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            left[r][c] = cell_mean(r, c, pad, C - pad, 0, off);
            right[r][c] = cell_mean(r, c, pad, C - pad, C - off, C);
            top[r][c] = cell_mean(r, c, 0, off, pad, C - pad);
            bottom[r][c] = cell_mean(r, c, C - off, C, pad, C - pad);
        }
    double sum = 0;
    int n = 0;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c + 1 < 8; ++c) {
            sum += std::fabs(right[r][c] - left[r][c + 1]);
            ++n;
        }
    for (int r = 0; r + 1 < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            sum += std::fabs(bottom[r][c] - top[r + 1][c]);
            ++n;
        }
    return n ? (float)(sum / n) : 0.f;
}

geom::Quad refine_quad(const Gray& g, const geom::Quad& quad, const std::vector<float>& steps) {
    geom::Quad q = geom::order_quad(quad);
    float x0 = q[0].x, x1 = q[1].x, y0 = q[0].y, y1 = q[2].y;
    float best = grid_metric(g, axis_quad(x0, x1, y0, y1));
    for (float st : steps) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (int edge = 0; edge < 4; ++edge)
                for (int sgn : {-1, 1}) {
                    float a = x0, b = x1, c = y0, d = y1;
                    if (edge == 0) a += sgn * st;
                    else if (edge == 1) b += sgn * st;
                    else if (edge == 2) c += sgn * st;
                    else d += sgn * st;
                    if (b - a < 40 || d - c < 40) continue;
                    float sc = grid_metric(g, axis_quad(a, b, c, d));
                    if (sc > best + 1e-6f) {
                        best = sc;
                        x0 = a; x1 = b; y0 = c; y1 = d;
                        improved = true;
                    }
                }
        }
    }
    // sub-pixel finish (parabola through the 3 points around each edge)
    for (int pass = 0; pass < 2; ++pass) {
        for (int edge = 0; edge < 4; ++edge) {
            float vals[3];
            for (int k = 0; k < 3; ++k) {
                float v[4] = {x0, x1, y0, y1};
                v[edge] += (float)(k - 1);
                vals[k] = grid_metric(g, axis_quad(v[0], v[1], v[2], v[3]));
            }
            float den = vals[0] - 2 * vals[1] + vals[2];
            if (std::fabs(den) > 1e-6f) {
                float shift = 0.5f * (vals[0] - vals[2]) / den;
                shift = std::max(-1.f, std::min(1.f, shift));
                if (edge == 0) x0 += shift;
                else if (edge == 1) x1 += shift;
                else if (edge == 2) y0 += shift;
                else y1 += shift;
            }
        }
    }
    return axis_quad(x0, x1, y0, y1);
}

}  // namespace

img::Image warp_board(const img::Image& frame, const geom::Quad& quad) {
    return geom::warp_quad(frame, quad, WARP_PX);
}

BoardDetect find_board(const img::Image& frame) {
    BoardDetect d;
    if (frame.empty()) return d;
    const int W = frame.w, H = frame.h;
    Gray gray = to_gray(frame);
    Gray blurred = blur5(gray);

    std::vector<std::array<P2, 4>> cands;
    Scratch sc;
    add_contour_quads(blurred, cands, sc);
    add_mask_quads(gray, cands, sc);

    bool have_best = false;
    float best_score = -1.f;
    geom::Quad best_quad{};
    std::set<std::array<int, 8>> seen;
    for (const auto& c : cands) {
        geom::Quad q = order_quad_pts(c);
        std::array<int, 8> key{(int)std::lround(q[0].x), (int)std::lround(q[0].y), (int)std::lround(q[1].x),
                               (int)std::lround(q[1].y), (int)std::lround(q[2].x), (int)std::lround(q[2].y),
                               (int)std::lround(q[3].x), (int)std::lround(q[3].y)};
        if (!seen.insert(key).second) continue;
        float sides[4];
        float mn = 1e30f, mx = 0.f;
        for (int i = 0; i < 4; ++i) {
            sides[i] = std::hypot(q[(i + 1) % 4].x - q[i].x, q[(i + 1) % 4].y - q[i].y);
            mn = std::min(mn, sides[i]);
            mx = std::max(mx, sides[i]);
        }
        if (mn < 40.f) continue;                       // too tiny to be a board
        if (mx / std::max(1.f, mn) > 1.45f) continue;   // a board is a square, not a panel
        float sc = geom::checkerboard_score(geom::warp_quad(frame, q, SCREEN_PX));
        if (!have_best || sc > best_score) {
            have_best = true;
            best_score = sc;
            best_quad = q;
        }
    }

    if (have_best && best_score >= kRefineMinScore) {
        geom::Quad o = geom::order_quad(best_quad);
        float side = std::min(o[1].x - o[0].x, o[2].y - o[1].y);
        std::vector<float> steps;
        for (float f : {0.02f, 0.01f, 0.005f, 0.0025f, 0.001f, 0.0005f})
            steps.push_back(std::max(1.f, std::round(side * f)));
        geom::Quad rq = refine_quad(gray, o, steps);
        float rsc = geom::checkerboard_score(warp_board(frame, rq));
        d.method = "contour";
        if (rsc >= best_score) {
            d.quad = rq;
            d.score = rsc;
        } else {
            d.quad = o;
            d.score = best_score;
        }
        d.ok = d.score >= kMinBoardScore;
        return d;
    }

    // fallback: assume the board is a centred square covering the smaller side
    float side = (float)std::min(H, W);
    float x0 = (float)((W - side) / 2.0f), y0 = (float)((H - side) / 2.0f);
    d.quad = {geom::Pt(x0, y0), geom::Pt(x0 + side, y0), geom::Pt(x0 + side, y0 + side), geom::Pt(x0, y0 + side)};
    d.score = geom::checkerboard_score(warp_board(frame, d.quad));
    d.method = "centered-square-fallback";
    d.ok = d.score >= kMinBoardScore;
    return d;
}

void cell_diffs(const img::Image& prev_in, const img::Image& cur_in, float out[8][8]) {
    img::Image ra, rb;
    const img::Image* a = &prev_in;
    const img::Image* b = &cur_in;
    if (prev_in.w != WARP_PX || prev_in.h != WARP_PX) {
        ra = img::resize(prev_in, WARP_PX, WARP_PX);
        a = &ra;
    }
    if (cur_in.w != WARP_PX || cur_in.h != WARP_PX) {
        rb = img::resize(cur_in, WARP_PX, WARP_PX);
        b = &rb;
    }
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            double acc = 0;
            int n = 0;
            for (int y = r * 100; y < (r + 1) * 100; ++y)
                for (int x = c * 100; x < (c + 1) * 100; ++x) {
                    const uint8_t* pa = a->at(x, y);
                    const uint8_t* pb = b->at(x, y);
                    for (int k = 0; k < 3; ++k) acc += std::fabs((double)pa[k] - (double)pb[k]);
                    n += 3;
                }
            out[r][c] = (float)(acc / std::max(1, n));
        }
}

bool board_changed(const img::Image& prev, const img::Image& cur, float threshold, float cell_diff) {
    float d[8][8];
    cell_diffs(prev, cur, d);
    int changed = 0;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            if (d[r][c] > cell_diff) ++changed;
    int need = std::max(1, (int)std::lround(threshold * 64.0f));
    return changed >= need;
}

bool any_cell_changed(const img::Image& prev, const img::Image& cur, float cell_diff) {
    float d[8][8];
    cell_diffs(prev, cur, d);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            if (d[r][c] > cell_diff) return true;
    return false;
}

}  // namespace vision
