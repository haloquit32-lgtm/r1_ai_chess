#include "pipeline.hpp"

#include <algorithm>
#include <cmath>

#include "chess.hpp"
#include "strings.hpp"
#include "version.hpp"

namespace app {

bool Pipeline::detect(const img::Image& frame, const int* bbox) {
    vision::BoardDetect d = vision::find_board(frame, bbox);
    if (!d.ok) return false;
    quad_ = d.quad;
    has_quad_ = true;
    return true;
}

void Pipeline::on_board(const vision::BoardRead& br) {
    placement_ = br.placement;
    turn_ = br.turn.empty() ? "w" : br.turn;
    flipped_ = br.flipped;
}

std::string Pipeline::position_fen() const {
    return placement_ + " " + (turn_ == "b" ? "b" : "w") + " - - 0 1";
}

OverlayState Pipeline::build(const img::Image& frame, const std::vector<uci::Info>& lines) const {
    OverlayState st;
    st.show_overlay = show_overlay;
    st.show_arrows = show_arrows;
    st.show_bar = show_bar;
    st.fen = position_fen();
    st.flipped = flipped_;
    if (!has_quad_) return st;
    st.has_board = true;
    st.quad = quad_;

    // --- board status
    chess::Board board = chess::Board::from_fen(st.fen);
    st.status = board.status();
    // is a real game going on? a legal position (one king each, pawns not on the back
    // ranks, the side that just moved is not in check) that is not already finished
    st.game_active = board.valid() && !board.game_over();

    // --- blue best-move arrows (only the best lines, nothing else)
    // with check_game on, nothing is drawn while there is no game in progress
    if (show_arrows && (!check_game || st.game_active)) {
        float cell = arrow::cell_size(quad_);
        for (size_t i = 0; i < lines.size() && i < 5; ++i) {
            const uci::Info& in = lines[i];
            if (in.pv.empty()) continue;
            std::string move = in.pv.empty() ? "" : in.pv[0];
            auto pts = arrow::arrow_path_screen(move, quad_, flipped_);
            if (pts.size() < 2) continue;
            arrow::Shape sh = arrow::arrow_shape(pts, cell);
            if (!sh.valid()) continue;
            arrow::Drawn d;
            d.shape = std::move(sh);
            d.uci = move;
            d.rank = (int)i;
            d.color = i == 0 ? arrow::kBlue : arrow::kBlueLight;
            st.arrows.push_back(std::move(d));
        }
    }

    // --- evaluation bar: hidden while the site's own bar is on screen
    if (show_bar) {
        st.bar.rect = evalbar::bar_rect(quad_, bar_cfg);
        evalbar::Rect strip;
        strip.x0 = st.bar.rect.x0 - 64;
        strip.x1 = st.bar.rect.x1 + 4;
        strip.y0 = st.bar.rect.y0;
        strip.y1 = st.bar.rect.y1;
        st.site_bar = evalbar::site_bar_present(frame, strip);
        if (!st.site_bar && !lines.empty()) {
            evalbar::apply_score(st.bar, lines[0], white_to_move());
            st.bar.valid = st.bar.valid && !st.bar.label.empty();
            st.depth = lines[0].depth;
        }
    }

    // --- overlay corner label (English only)
    std::string lbl = std::string(kAppName) + " " + kAppVersion;
    lbl += "  |  ";
    if (!st.status.empty() && st.status != "check") lbl += st.status + "  |  ";
    else if (st.status == "check") lbl += "check  |  ";
    if (st.depth > 0) lbl += "depth " + std::to_string(st.depth) + "  |  ";
    if (st.site_bar) lbl += std::string(str::kBarSiteDetected);
    st.label = lbl;
    return st;
}

}  // namespace app
