// pipeline.hpp — joins the pieces: board quad -> CNN read -> FEN -> Stockfish lines ->
// what the overlay has to draw (blue best-move arrows + the doubled eval bar).
#pragma once

#include <string>
#include <vector>

#include "arrow.hpp"
#include "boardfind.hpp"
#include "boardreader.hpp"
#include "evalbar.hpp"
#include "geom.hpp"
#include "image.hpp"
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
    bool game_active = false;        // a real game is in progress (legal, not finished position)
    std::vector<arrow::Drawn> arrows;
    evalbar::Bar bar;
    std::string fen;
    std::string status;              // "", "check", "checkmate", "stalemate", "draw", "invalid"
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
    // Detect the board in the frame (uses `bbox` if the user picked one). Keeps the quad.
    bool detect(const img::Image& frame, const int* bbox = nullptr);

    // New board reading from the CNN (already canonical: rank 8 on top).
    void on_board(const vision::BoardRead& br);
    const std::string& placement() const { return placement_; }
    bool flipped() const { return flipped_; }
    std::string position_fen() const;
    bool white_to_move() const { return turn_ == "w"; }

    OverlayState build(const img::Image& frame, const std::vector<uci::Info>& lines) const;

    bool show_overlay = true;
    bool show_arrows = true;
    bool show_bar = true;
    bool check_game = true;          // arrows only when the position is a live game
    evalbar::Config bar_cfg;

private:
    bool has_quad_ = false;
    geom::Quad quad_{};
    std::string placement_ = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
    std::string turn_ = "w";
    bool flipped_ = false;
};

}  // namespace app
