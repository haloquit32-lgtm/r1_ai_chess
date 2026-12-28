// boardreader.hpp — warped 800x800 board -> 8x8 piece classes -> placement/FEN.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "cnn.hpp"
#include "image.hpp"

namespace vision {

struct BoardRead {
    int labels[8][8]{};            // 0 empty, 1..6 white P,N,B,R,Q,K, 7..12 black (canonical: rank 8 on top)
    float prob[8][8][13]{};
    float conf = 0.0f;
    bool flipped = false;          // the board on screen was rotated 180 (black at the bottom)
    std::string placement;         // FEN placement only
    std::string turn = "w";        // from the last-move highlight when it can be read
    bool turn_known = false;       // the highlight told the side to move (v3.6 last_turn != None)
    std::string last_move;         // "e2e4" read from the two tinted squares ("" = unknown)
};

class BoardReader {
public:
    bool load(const std::string& weights_path, std::string* err = nullptr) { return cnn_.load(weights_path, err); }
    const Cnn& net() const { return cnn_; }

    // warped: 800x800 BGR board
    BoardRead read(const img::Image& warped) const;

    static std::string placement_from(const int labels[8][8]);
    static void rotate180(const int in[8][8], int out[8][8]);
    static bool looks_flipped(const int labels[8][8]);
    // (row, col) of squares tinted as the site's last-move highlight
    static std::vector<std::pair<int, int>> highlight_squares(const img::Image& warped);
    // split the warped 800x800 board into 64 cells of `size`x`size` (row-major, top-left first)
    static void cells_from_board(const img::Image& warped, int size, std::vector<uint8_t>& out);

private:
    Cnn cnn_;
};

}  // namespace vision
