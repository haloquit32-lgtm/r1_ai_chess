// tracker.hpp — the v3.6 game tracker and the fast local move detection (port of
// boardvlm/live.py: BoardTracker, detect_simple_move, _changed_cells, _move_cells,
// think.castling_candidates).
//
// A screenshot does not tell who moves next. Once the first position is known every
// following position differs by exactly one legal move -> the turn flips and the castling
// rights / en-passant square are updated by the rules themselves.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chess.hpp"
#include "image.hpp"

namespace app {

// FEN placement only (no side to move): the same as python-chess board_fen().
std::string placement_of(const chess::Board& b);

// O-O / O-O-O of the side to move: legal once the right rook's castling right is granted
// (the tracked board may have lost the right because a screenshot does not show it).
std::vector<std::pair<chess::Board, chess::Move>> castling_candidates(const chess::Board& b);

class BoardTracker {
public:
    bool has() const { return has_; }
    const chess::Board& board() const { return board_; }
    void clear() { has_ = false; }
    // accept a corrected side to move (v3.6 _detect_with_other_side)
    void flip_turn() { if (has_) board_.turn ^= 1; }

    // Feed a recognised board (its turn may be a guess). Returns (board, status):
    //   "first frame", "unchanged", "move", "move (castling)", "move (side to move corrected)",
    //   "move (castling, side to move corrected)", "move (by highlight)",
    //   "reset (no single-move transition)", "invalid (position is not legal)"
    std::pair<chess::Board, std::string> update(const chess::Board& rec, bool turn_known,
                                                const std::string& last_move_uci);
    // Push a move found locally (no CNN read) onto the tracked game.
    std::pair<chess::Board, std::string> apply_move(const chess::Move& mv);

    std::string last_move_uci;

private:
    bool has_ = false;
    chess::Board board_;
};

// (row, col) of squares whose mean colour changed by more than `cell_diff`
// (row 0 = rank 8, col 0 = file a).
std::vector<std::pair<int, int>> changed_cells(const img::Image& prev, const img::Image& cur,
                                               float cell_diff = 8.0f);

// Squares (row, col) whose piece changes when `mv` is played, in warped-image coordinates
// (row 0 = top of the picture). `flipped` = the board on screen is rotated 180.
std::vector<std::pair<int, int>> move_cells(const chess::Board& b, const chess::Move& mv, bool flipped);

// The one legal move that explains the change prev -> cur, or nothing when the change is
// not one unambiguous move (castling, promotion, undo, mid-animation frames).
std::optional<chess::Move> detect_simple_move(const chess::Board& b, const img::Image& prev,
                                              const img::Image& cur, bool flipped,
                                              const std::vector<std::pair<int, int>>& extra = {});

}  // namespace app
