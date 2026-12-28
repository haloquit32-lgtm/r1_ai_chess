#include "evalbar.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace evalbar {

bool eval_share(const uci::Info& info, bool white_to_move, double& share, std::string& label) {
    if (!info.has_score) return false;
    auto [kind, val] = uci::score_to_white(info, white_to_move);
    if (kind == "mate") share = val > 0 ? 1.0 : 0.0;
    else share = 0.5 + 0.5 * std::tanh(val / Config{}.tanh_scale);
    share = std::min(1.0, std::max(0.0, share));
    label = uci::format_score(kind, val);
    return true;
}

Rect bar_rect(const geom::Quad& quad, const Config& cfg) {
    geom::Quad q = geom::order_quad(quad);
    float side = 0;
    for (int i = 0; i < 4; ++i) side += geom::len(q[(i + 1) % 4] - q[i]);
    side /= 4.0f;
    float cell = side / 8.0f;
    float w = std::max(cfg.min_w, std::min(cfg.max_w, cell * cfg.width_frac));
    float gap = std::max(2.0f, cell * cfg.gap_frac);
    float left_x = std::min(std::min(q[0].x, q[3].x), std::min(q[1].x, q[2].x));
    Rect r;
    r.x1 = (int)std::lround(left_x - gap);
    r.x0 = (int)std::lround(r.x1 - w);
    r.y0 = (int)std::lround(std::min(std::min(q[0].y, q[1].y), std::min(q[2].y, q[3].y)));
    r.y1 = (int)std::lround(std::max(std::max(q[0].y, q[1].y), std::max(q[2].y, q[3].y)));
    return r;
}

void apply_score(Bar& bar, const uci::Info& info, bool white_to_move) {
    double share = 0.5;
    std::string label;
    if (!eval_share(info, white_to_move, share, label)) return;
    bar.valid = true;
    bar.white_share = share;
    bar.label = label;
    bar.white_ahead = share >= 0.5;
    // v4.0: White winning -> digits at the bottom of the bar; Black winning -> at the top.
    bar.label_top = share < 0.5;
}

bool site_bar_present(const img::Image& frame, const Rect& area, float* score) {
    if (score) *score = 0.0f;
    if (frame.empty()) return false;
    int xa = std::max(0, area.x0), xb = std::min(frame.w - 1, area.x1);
    int ya = std::max(0, area.y0), yb = std::min(frame.h - 1, area.y1);
    int h = yb - ya;
    if (xb - xa < 2 || h < 40) return false;

    std::vector<float> lum(h);
    std::vector<double> pre(h + 1, 0.0), pre2(h + 1, 0.0);
    int good_run = 0, best_run = 0;
    float best_delta = 0.0f;
    for (int x = xa; x <= xb; ++x) {
        for (int y = 0; y < h; ++y) {
            const uint8_t* p = frame.at(x, ya + y);
            lum[y] = img::luma(p);
            pre[y + 1] = pre[y] + lum[y];
            pre2[y + 1] = pre2[y] + (double)lum[y] * lum[y];
        }
        double total = pre[h], total2 = pre2[h];
        double best_sse = 1e18;
        float best_d = 0.0f;
        int lo = (int)(h * 0.12), hi = (int)(h * 0.88);
        for (int t = lo; t <= hi; t += 2) {
            double s1 = pre[t], s2 = total - s1;
            double q1 = pre2[t], q2 = total2 - q1;
            double sse = (q1 - s1 * s1 / t) + (q2 - s2 * s2 / (h - t));
            if (sse < best_sse) {
                best_sse = sse;
                best_d = (float)std::fabs(s1 / t - s2 / (h - t));
            }
        }
        double resid = std::sqrt(std::max(0.0, best_sse) / h);
        bool ok = resid < 14.0 && best_d > 45.0f;
        if (ok) {
            ++good_run;
            best_run = std::max(best_run, good_run);
            best_delta = std::max(best_delta, best_d);
        } else {
            good_run = 0;
        }
    }
    if (score) *score = best_delta;
    // a real bar is at least ~3 px wide and ~1/8 of the board height tall (checked via the run)
    return best_run >= 3 && best_delta > 45.0f;
}

}  // namespace evalbar
