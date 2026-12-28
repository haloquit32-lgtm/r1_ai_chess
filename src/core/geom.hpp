// geom.hpp — points, quads, homography (used by arrow geometry and by the board warp).
#pragma once

#include <array>
#include <cmath>

#include "image.hpp"

namespace geom {

struct Pt {
    float x = 0, y = 0;
    Pt() = default;
    Pt(float x_, float y_) : x(x_), y(y_) {}
    Pt operator+(const Pt& o) const { return {x + o.x, y + o.y}; }
    Pt operator-(const Pt& o) const { return {x - o.x, y - o.y}; }
    Pt operator*(float k) const { return {x * k, y * k}; }
};

inline float len(const Pt& p) { return std::sqrt(p.x * p.x + p.y * p.y); }

// Quad order: TL, TR, BR, BL (screen coordinates).
using Quad = std::array<Pt, 4>;

// Orders 4 arbitrary points TL, TR, BR, BL.
Quad order_quad(const Quad& q);

struct Homography {
    double m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    static Homography from_points(const Quad& src, const Quad& dst);
    Pt map(const Pt& p) const;
};

// Warps the quad of `src` into a square `size x size` image (bilinear sampling).
img::Image warp_quad(const img::Image& src, const Quad& quad, int size);

// Average colour per square of a warped 800x800 board: out[8][8][3], row 0 = rank 8.
void square_means(const img::Image& warped, float out[8][8][3]);

// 8x8 per-square plain colour: median of the border ring of each square.
void cell_colours(const img::Image& warped, float out[8][8][3]);

// 0.5 = noise, 1.0 = perfect 8x8 checkerboard alternation.
float checkerboard_score(const img::Image& warped);

}  // namespace geom
