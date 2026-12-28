#include "pipeline.hpp"

#include <algorithm>
#include <cmath>

#include "chess.hpp"
#include "strings.hpp"
#include "version.hpp"

namespace app {

bool Pipeline::detect(const img::Image& frame) {
    vision::BoardDetect d = vision::find_board(frame);
    if (!d.ok) return false;
    quad_ = d.quad;
    has_quad_ = true;
    return true;
}

std::string Pipeline::on_board(const vision::BoardRead& br, bool turn_known, const std::string& last_move) {
    // v3.6 _cnn_sync: without a highlight the side to move is the one the tracked game knows
    std::string turn = turn_known ? (br.turn == "b" ? "b" : "w")
                                  : (tracker_.has() && tracker_.board().turn == chess::BLACK ? "b" : "w");
    chess::Board rec = chess::Board::from_placement(br.placement, turn);
    flipped_ = br.flipped;
    auto res = tracker_.update(rec, turn_known, last_move);
    tracker_status_ = res.second;
    return res.second;
}

std::string Pipeline::on_move(const chess::Move& mv) {
    auto res = tracker_.apply_move(mv);
    tracker_status_ = res.second;
    return res.second;
}

std::string Pipeline::position_fen() const {
    if (!tracker_.has()) return "";
    return tracker_.board().fen();
}

OverlayState Pipeline::build(const img::Image& frame, const std::vector<uci::Info>& lines) const {
    OverlayState st;
    st.show_overlay = show_overlay;
    st.show_arrows = show_arrows;
    st.show_bar = show_bar;
    st.flipped = flipped_;
    st.tracker_status = tracker_status_;
    if (!has_quad_) return st;
    st.has_board = true;
    st.quad = quad_;
    if (!tracker_.has()) return st;

    const chess::Board& board = tracker_.board();
    st.fen = board.fen();

    // --- board status (check / checkmate / stalemate / draw)
    st.status = board.status();
    // Is a real game going on? Decided from the board itself: a real position (both kings,
    // no pawns on the back ranks) that is not the initial setup (a move has been made) and
    // is not finished (checkmate / stalemate / dead draw).
    st.game_active = board.live_game();

    const bool live = !check_game || st.game_active;

    // --- blue best-move arrows (only the best lines, nothing else)
    // v3.6: a move that is not legal on the CURRENT board is a leftover of the previous
    // position - never draw it.
    if (show_arrows && live) {
        float cell = arrow::cell_size(quad_);
        for (size_t i = 0; i < lines.size() && i < 5; ++i) {
            const uci::Info& in = lines[i];
            if (in.pv.empty()) continue;
            const std::string& move = in.pv[0];
            chess::Move mv = board.parse_uci(move);
            if (mv.from < 0) continue;                 // not legal here -> stale line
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
    if (show_bar && live) {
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
    if (check_game && !st.game_active && st.status.empty()) lbl += "waiting for a move  |  ";
    if (st.site_bar) lbl += std::string(str::kBarSiteDetected);
    st.label = lbl;
    return st;
}

}  // namespace app
