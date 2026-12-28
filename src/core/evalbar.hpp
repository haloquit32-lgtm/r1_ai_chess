// evalbar.hpp — the evaluation bar (2x bigger than v3.x, with a score label) and the
// detector that tells whether the chess site already draws its own bar on screen.
#pragma once

#include <string>

#include "geom.hpp"
#include "image.hpp"
#include "uci.hpp"

namespace evalbar {

struct Rect {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int w() const { return x1 - x0; }
    int h() const { return y1 - y0; }
};

struct Config {
    // v4.0: twice the old width (old: clamp(cell * 0.06, 3, 10) px)
    float width_frac = 0.12f;     // per cell
    float min_w = 6.0f;
    float max_w = 20.0f;
    float gap_frac = 0.03f;       // gap to the board, per cell
    double tanh_scale = 450.0;    // cp -> share curve
};

struct Bar {
    bool valid = false;
    Rect rect;                    // screen (frame) coordinates
    double white_share = 0.5;     // 0..1, 1 = White wins
    std::string label;            // "+0.35", "-1.20", "#3", "#-2"
    bool white_ahead = false;
    bool label_top = false;       // true: digits go ABOVE the bar (Black is winning)
};

// Converts a Stockfish info line into (white share, label). False when no score.
bool eval_share(const uci::Info& info, bool white_to_move, double& share, std::string& label);

// Bar rect left of the board quad (frame coordinates).
Rect bar_rect(const geom::Quad& quad, const Config& cfg);

// Fills share/label/white_ahead/label_top for the state.
void apply_score(Bar& bar, const uci::Info& info, bool white_to_move);

// True when an eval bar of the chess site itself is visible in `area` (the strip left of
// the board). `score` = the luminance step of the best column run (0..255), higher = surer.
bool site_bar_present(const img::Image& frame, const Rect& area, float* score = nullptr);

}  // namespace evalbar
