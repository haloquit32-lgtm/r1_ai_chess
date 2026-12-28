// boardfind.hpp — locate the chessboard in a screenshot (axis-aligned board: the usual
// chess-site layout), refine the edges to the pixel and validate with the checkerboard score.
#pragma once

#include <optional>

#include "geom.hpp"
#include "image.hpp"

namespace vision {

struct BoardDetect {
    geom::Quad quad;        // frame coordinates (TL, TR, BR, BL)
    float score = 0.0f;     // checkerboard score of the warped board (1.0 = perfect)
    bool ok = false;
};

// Auto-detect. `bbox` (x0,y0,x1,y1) overrides the detection when the user picked the board.
BoardDetect find_board(const img::Image& frame, const int* bbox = nullptr);

// Warped 800x800 board for a quad (frame coordinates).
img::Image warp_board(const img::Image& frame, const geom::Quad& quad);

}  // namespace vision
