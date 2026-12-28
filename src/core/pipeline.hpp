// pipeline.hpp — joins the pieces: board quad -> CNN read (or a locally detected move) ->
// tracked game (BoardTracker) -> FEN -> Stockfish lines -> what the overlay draws
// (blue best-move arrows + the doubled eval bar). Mechanics follow v3.6 live.py.
#pragma once

#include <string>
#include <vector>

#include "arrow.hpp"
#include "boardfind.hpp"
#include "boardreader.hpp"
#include "evalbar.hpp"
#include "geom.hpp"
#include "image.hpp"
#include "tracker.hpp"
#include "uci.hpp"

namespace app {

struct OverlayState {
    bool has_board = false;
    geom::Quad quad{};
    bool flipped = false;
    bool show_overlay = true;
    bool show_arrows = true;
    bool show_bar = true;
    bool site_bar = false;           // the site's own eval bar is on screen -> ours is hidden
    bool game_active = false;        // a real game is on (not the start setup, not over)
    std::vector<arrow::Drawn> arrows;
    evalbar::Bar bar;
    std::string fen;
    std::string status;              // "", "check", "checkmate", "stalemate", "draw", "invalid"
    std::string tracker_status;      // "move", "reset ...", "invalid (position is not legal)", ...
    int depth = 0;
    std::string label;               // one status line for the overlay corner
};

class Pipeline {
public:
    // Board geometry.
    void set_quad(const geom::Quad& q) { quad_ = q; has_quad_ = true; }
    void clear_quad() { has_quad_ = false; }
    bool has_quad() const { return has_quad_; }
    const geom::Quad& quad() const { return quad_; }
    // Auto-detect the board in the frame (v3.6 find_board). Keeps the quad when found.
    bool detect(const img::Image& frame);

    // A CNN reading of the board (already canonical: rank 8 on top). `turn_known` = the
    // image showed the side to move (last-move highlight), `last_move` = that highlight
    // (uci from+to) when it can be read. Returns the tracker status string.
    std::string on_board(const vision::BoardRead& br, bool turn_known = true,
                         const std::string& last_move = "");
    // A move found locally (no CNN read): pushes it onto the tracked game.
    std::string on_move(const chess::Move& mv);
    bool has_board() const { return tracker_.has(); }
    const chess::Board& board() const { return tracker_.board(); }
    void reset_board() { tracker_.clear(); }
    void flip_turn() { tracker_.flip_turn(); }
    bool flipped() const { return flipped_; }
    std::string position_fen() const;
    bool white_to_move() const { return tracker_.has() && tracker_.board().turn == chess::WHITE; }

    OverlayState build(const img::Image& frame, const std::vector<uci::Info>& lines) const;

    bool show_overlay = true;
    bool show_arrows = true;
    bool show_bar = true;
    bool check_game = true;          // arrows only when the position is a live game
    evalbar::Config bar_cfg;

private:
    std::string tracker_status_;
    bool has_quad_ = false;
    geom::Quad quad_{};
    BoardTracker tracker_;
    bool flipped_ = false;
};

}  // namespace app
