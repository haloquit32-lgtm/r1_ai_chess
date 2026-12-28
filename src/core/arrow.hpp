// arrow.hpp — best-move arrows in the chess.com look (tapered shaft + swept head, L-shaped
// for knight moves), drawn blue only.
#pragma once

#include <string>
#include <vector>

#include "geom.hpp"

namespace arrow {

using geom::Pt;
using geom::Quad;

constexpr float DEFAULT_SCALE = 0.70f;
constexpr float BEND_FRAC = 0.30f;       // fillet radius of the knight L-bend, in squares (crisp "Г")

struct Color {
    uint8_t r, g, b;
};
// the only arrow colours: blue (best line) and a lighter blue (2nd/3rd lines)
inline constexpr Color kBlue = {30, 115, 255};
inline constexpr Color kBlueLight = {95, 170, 255};

float cell_size(const Quad& quad);
// screen position of a square centre; flipped = board rotated 180 (black at the bottom)
Pt square_center_screen(int square, const Quad& quad, bool flipped, float warp = 800.0f);

// corner square of the L path for a knight move, -1 otherwise
int knight_bend_square(int from, int to);

// screen polyline: [tail, tip] or [tail, corner, tip]
std::vector<Pt> arrow_path_screen(const std::string& uci, const Quad& quad, bool flipped);

struct Shape {
    std::vector<Pt> shaft;      // tapered polygon
    std::vector<Pt> head;       // swept arrowhead polygon
    std::vector<Pt> path;       // centre line (for diagnostics)
    float total_len = 0;
    bool valid() const { return shaft.size() >= 3 && head.size() >= 3; }
};

// Builds the polygons (screen coordinates). `cell` = board side / 8 in pixels.
Shape arrow_shape(const std::vector<Pt>& path_pts, float cell, float k = DEFAULT_SCALE);

struct Drawn {
    Shape shape;
    Color color;
    std::string uci;
    int rank = 0;
};

}  // namespace arrow
