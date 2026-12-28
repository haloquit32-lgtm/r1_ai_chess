#include "boardfind.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace vision {

namespace {
constexpr int BOARD = 800;
constexpr int REFINE_PX = 160;

float gray_at(const img::Image& g, int x, int y) { return img::luma(g.at(x, y)); }

// Gray copy resized so that the longer side <= max_side.
img::Image gray_small(const img::Image& frame, int max_side, float& scale) {
    int w = frame.w, h = frame.h;
    scale = 1.0f;
    if (std::max(w, h) > max_side) {
        scale = (float)max_side / (float)std::max(w, h);
        img::Image r = img::resize(frame, (int)std::lround(w * scale), (int)std::lround(h * scale));
        return r;
    }
    return frame;
}

// Best equally-spaced comb of 9 lines in `prof` (length n): returns {offset(center), period, score}.
void best_comb(const std::vector<float>& prof, float& out_o, float& out_p, float& out_score) {
    int n = (int)prof.size();
    out_o = 0; out_p = 0; out_score = 0;
    // prefix sums for the line sums
    std::vector<double> pre(n + 1, 0);
    for (int i = 0; i < n; ++i) pre[i + 1] = pre[i] + prof[i];
    auto sum = [&](int a, int b) { a = std::max(0, a); b = std::min(n, b); return (b > a) ? (pre[b] - pre[a]) / (b - a) : 0.0; };
    for (int p = 18; p <= n / 8; ++p) {
        for (int o = 0; o + 8 * p < n; o += 1) {
            double lines = 0, mids = 0;
            for (int k = 0; k <= 8; ++k) lines += sum(o + k * p - 1, o + k * p + 2);
            for (int k = 0; k < 8; ++k) mids += sum(o + k * p + p / 2 - 1, o + k * p + p / 2 + 2);
            double sc = lines / 9.0 * 3.0 - mids / 8.0;      // edge energy on the 9 lines, low between
            if (sc > out_score) { out_score = (float)sc; out_o = (float)o; out_p = (float)p; }
        }
    }
}

float grid_metric(const img::Image& frame, float x0, float y0, float x1, float y1) {
    geom::Quad q = {geom::Pt(x0, y0), geom::Pt(x1, y0), geom::Pt(x1, y1), geom::Pt(x0, y1)};
    img::Image w = geom::warp_quad(frame, q, REFINE_PX);
    int c = REFINE_PX / 8;                 // 20 px cells
    int off = std::max(1, (int)std::lround(c * 0.12));
    int pad = off;
    auto cellmean = [&](int r, int col, int y0_, int y1_, int x0_, int x1_) {
        double acc = 0; int n = 0;
        for (int y = y0_; y < y1_; ++y)
            for (int x = x0_; x < x1_; ++x) { acc += img::luma(w.at(col * c + x, r * c + y)); ++n; }
        return acc / std::max(1, n);
    };
    double total = 0; int cnt = 0;
    for (int r = 0; r < 8; ++r)
        for (int col = 0; col + 1 < 8; ++col) {
            double left_next = cellmean(r, col + 1, pad, c - pad, 0, off);
            double right_cur = cellmean(r, col, pad, c - pad, c - off, c);
            total += std::fabs(right_cur - left_next); ++cnt;
        }
    for (int col = 0; col < 8; ++col)
        for (int r = 0; r + 1 < 8; ++r) {
            double top_next = cellmean(r + 1, col, 0, off, pad, c - pad);
            double bottom_cur = cellmean(r, col, c - off, c, pad, c - pad);
            total += std::fabs(bottom_cur - top_next); ++cnt;
        }
    return (float)(total / std::max(1, cnt));
}

void refine(img::Image frame, geom::Quad& q) {
    geom::Quad o = geom::order_quad(q);
    float x0 = o[0].x, x1 = o[1].x, y0 = o[0].y, y1 = o[3].y;
    float best = grid_metric(frame, x0, y0, x1, y1);
    for (int st : {8, 4, 2, 1}) {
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
                    float sc = grid_metric(frame, a, c, b, d);
                    if (sc > best + 1e-4f) { best = sc; x0 = a; x1 = b; y0 = c; y1 = d; improved = true; }
                }
        }
    }
    q = {geom::Pt(x0, y0), geom::Pt(x1, y0), geom::Pt(x1, y1), geom::Pt(x0, y1)};
}

}  // namespace

img::Image warp_board(const img::Image& frame, const geom::Quad& quad) {
    return geom::warp_quad(frame, quad, BOARD);
}

BoardDetect find_board(const img::Image& frame, const int* bbox) {
    BoardDetect d;
    if (frame.empty()) return d;
    if (bbox) {
        d.quad = {geom::Pt((float)bbox[0], (float)bbox[1]), geom::Pt((float)bbox[2], (float)bbox[1]),
                  geom::Pt((float)bbox[2], (float)bbox[3]), geom::Pt((float)bbox[0], (float)bbox[3])};
        img::Image w = warp_board(frame, d.quad);
        d.score = geom::checkerboard_score(w);
        d.ok = d.score >= 0.70f;
        return d;
    }
    float scale = 1.0f;
    img::Image small = gray_small(frame, 900, scale);
    int W = small.w, H = small.h;
    std::vector<float> gx(W, 0.f), gy(H, 0.f);
    for (int y = 1; y + 1 < H; ++y) {
        for (int x = 1; x + 1 < W; ++x) {
            float c = img::luma(small.at(x, y));
            gx[x] += std::fabs(img::luma(small.at(x + 1, y)) - img::luma(small.at(x - 1, y)));
            gy[y] += std::fabs(img::luma(small.at(x, y + 1)) - img::luma(small.at(x, y - 1)));
        }
        (void)0;
    }
    // normalize profiles: mean edge energy per pixel of the perpendicular direction
    for (int x = 0; x < W; ++x) gx[x] /= std::max(1, H);
    for (int y = 0; y < H; ++y) gy[y] /= std::max(1, W);

    float bx, px, sx, by, py, sy;
    best_comb(gx, bx, px, sx);
    best_comb(gy, by, py, sy);
    if (px <= 0 || py <= 0) return d;
    // the board is square: if the two periods differ the weaker axis is re-run constrained
    if (std::fabs(px - py) > std::max(2.0f, 0.05f * std::max(px, py))) {
        // choose the axis with the stronger comb and search the other one with a fixed period
        bool use_x = (sx * std::min(1.f, px / py) >= sy * std::min(1.f, py / px));
        if (use_x) {
            int p = (int)std::lround(px);
            double best = 0;
            for (int o = 0; o + 8 * p < H; ++o) {
                double s = 0;
                for (int k = 0; k <= 8; ++k) { int a = std::max(0, o + k * p - 1), b = std::min(H, o + k * p + 2); double v = 0; for (int i = a; i < b; ++i) v += gy[i]; s += v / std::max(1, b - a); }
                if (s > best) { best = s; by = (float)o; py = (float)p; }
            }
        } else {
            int p = (int)std::lround(py);
            double best = 0;
            for (int o = 0; o + 8 * p < W; ++o) {
                double s = 0;
                for (int k = 0; k <= 8; ++k) { int a = std::max(0, o + k * p - 1), b = std::min(W, o + k * p + 2); double v = 0; for (int i = a; i < b; ++i) v += gx[i]; s += v / std::max(1, b - a); }
                if (s > best) { best = s; bx = (float)o; px = (float)p; }
            }
        }
        if (std::fabs(px - py) > std::max(2.0f, 0.05f * std::max(px, py))) return d;
    }
    float inv = 1.0f / scale;
    float x0 = bx * inv, x1 = (bx + 8 * px) * inv, y0 = by * inv, y1 = (by + 8 * py) * inv;
    if (x1 > frame.w || y1 > frame.h || x0 < 0 || y0 < 0) return d;
    geom::Quad q = {geom::Pt(x0, y0), geom::Pt(x1, y0), geom::Pt(x1, y1), geom::Pt(x0, y1)};
    refine(frame, q);
    img::Image w = warp_board(frame, q);
    float score = geom::checkerboard_score(w);
    if (score < 0.70f) return d;
    d.quad = q;
    d.score = score;
    d.ok = true;
    return d;
}

}  // namespace vision
