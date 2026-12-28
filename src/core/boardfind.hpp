// boardfind.hpp — locate the chessboard in a screenshot (port of v3.6 boardvlm/cv_board.py):
// Canny contours + bright/dark region quads -> checkerboard score -> grid-metric edge
// refinement with a sub-pixel finish; a centred square when nothing is found.
#pragma once

#include <string>

#include "geom.hpp"
#include "image.hpp"

namespace vision {

// v3.6: below this score the board counts as "not found" (the session asks for a re-detect)
inline constexpr float kMinBoardScore = 0.90f;
// below this the candidate is not worth refining (the centred-square fallback kicks in)
inline constexpr float kRefineMinScore = 0.70f;

struct BoardDetect {
    geom::Quad quad{};      // frame coordinates (TL, TR, BR, BL)
    float score = 0.0f;     // checkerboard score of the warped board (1.0 = perfect)
    bool ok = false;        // score >= kMinBoardScore
    std::string method;     // "contour" or "centered-square-fallback"
};

// Auto-detect: the board finds itself, no manual area needed.
BoardDetect find_board(const img::Image& frame);

// Warped 800x800 board for a quad (frame coordinates).
img::Image warp_board(const img::Image& frame, const geom::Quad& quad);

// 8x8 mean absolute pixel difference per square between two warped boards
// (row 0 = rank 8, col 0 = file a). v3.6 live._cell_diffs.
void cell_diffs(const img::Image& prev, const img::Image& cur, float out[8][8]);

// True when a piece has probably moved: at least `threshold * 64` squares differ by more
// than `cell_diff` (v3.6 live.board_changed, default 0.01 -> one square).
bool board_changed(const img::Image& prev, const img::Image& cur, float threshold = 0.01f,
                   float cell_diff = 8.0f);

// (row, col) of squares whose mean colour changed by more than `cell_diff`.
bool any_cell_changed(const img::Image& prev, const img::Image& cur, float cell_diff = 8.0f);

}  // namespace vision
