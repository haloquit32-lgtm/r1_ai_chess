// arrow.cpp — geometry of the best-move arrows (screen coordinates).
#include "arrow.hpp"

#include <algorithm>
#include <cmath>

namespace arrow {

namespace {
constexpr float WARP = 800.0f;
}  // namespace

float cell_size(const Quad& quad) {
    float sum = 0;
    for (int i = 0; i < 4; ++i) sum += geom::len(quad[(i + 1) % 4] - quad[i]);
    return sum / 4.0f / 8.0f;
}

Pt square_center_screen(int square, const Quad& quad, bool flipped, float warp) {
    // warped board is 800x800, row 0 = rank 8 (top)
    int f = square & 7, r = square >> 3;
    if (flipped) { f = 7 - f; r = 7 - r; }
    float cell = warp / 8.0f;
    Pt in((f + 0.5f) * cell, (7 - r + 0.5f) * cell);
    Quad warped = {Pt(0, 0), Pt(warp, 0), Pt(warp, warp), Pt(0, warp)};
    geom::Homography H = geom::Homography::from_points(warped, geom::order_quad(quad));
    return H.map(in);
}

int knight_bend_square(int from, int to) {
    int ff = from & 7, fr = from >> 3, tf = to & 7, tr = to >> 3;
    int df = std::abs(tf - ff), dr = std::abs(tr - fr);
    if (!((df == 1 && dr == 2) || (df == 2 && dr == 1))) return -1;
    // the long leg goes first (g1 -> g3 -> f3)
    return dr > df ? (tr * 8 + ff) : (fr * 8 + tf);
}

std::vector<Pt> arrow_path_screen(const std::string& uci, const Quad& quad, bool flipped) {
    std::vector<Pt> out;
    if (uci.size() < 4) return out;
    auto sq = [](const std::string& s, int at) -> int {
        int f = s[at] - 'a', r = s[at + 1] - '1';
        if (f < 0 || f > 7 || r < 0 || r > 7) return -1;
        return r * 8 + f;
    };
    int a = sq(uci, 0), b = sq(uci, 2);
    if (a < 0 || b < 0) return out;
    int bend = knight_bend_square(a, b);
    int squares[3] = {a, bend, b};
    int n = bend >= 0 ? 3 : 2;
    if (n == 2) squares[1] = b;
    for (int i = 0; i < n; ++i) out.push_back(square_center_screen(squares[i], quad, flipped, WARP));
    return out;
}

namespace {

void append_bezier(std::vector<Pt>& out, const Pt& a, const Pt& ctrl, const Pt& b, int n) {
    for (int i = 1; i <= n; ++i) {
        float t = (float)i / n, u = 1 - t;
        out.push_back(a * (u * u) + ctrl * (2 * u * t) + b * (t * t));
    }
}

// polyline with corners rounded by a quadratic fillet
std::vector<Pt> rounded_path(const std::vector<Pt>& pts, float radius) {
    std::vector<Pt> out;
    if (pts.empty()) return out;
    out.push_back(pts[0]);
    for (size_t i = 1; i + 1 < pts.size(); ++i) {
        const Pt& p = pts[i];
        Pt pa = pts[i - 1] - p, pb = pts[i + 1] - p;
        float la = geom::len(pa), lb = geom::len(pb);
        if (la < 1e-3f || lb < 1e-3f) continue;
        float cut_a = std::min(radius, la * 0.5f), cut_b = std::min(radius, lb * 0.5f);
        Pt a = p + pa * (cut_a / la);
        Pt b = p + pb * (cut_b / lb);
        out.push_back(a);
        append_bezier(out, a, p, b, 10);
        out.push_back(b);
    }
    out.push_back(pts.back());
    return out;
}

void resample(const std::vector<Pt>& in, float step, std::vector<Pt>& pts, std::vector<float>& s) {
    pts.clear();
    s.clear();
    if (in.empty()) return;
    pts.push_back(in[0]);
    s.push_back(0.0f);
    float acc = 0.0f;
    for (size_t i = 1; i < in.size(); ++i) {
        Pt a = in[i - 1], b = in[i];
        float seg = geom::len(b - a);
        if (seg < 1e-6f) continue;
        Pt dir = (b - a) * (1.0f / seg);
        float pos = 0.0f;
        while (acc + (seg - pos) >= step) {
            pos += step - acc;
            acc = 0.0f;
            pts.push_back(a + dir * pos);
            s.push_back(s.back() + step);
        }
        acc += (seg - pos);
    }
    // always keep the true tip
    if (geom::len(pts.back() - in.back()) > 1e-3f) {
        float last = s.back() + geom::len(in.back() - pts.back());
        pts.push_back(in.back());
        s.push_back(last);
    }
}

}  // namespace

Shape arrow_shape(const std::vector<Pt>& path_pts, float cell, float k) {
    Shape sh;
    if (path_pts.size() < 2) return sh;
    std::vector<Pt> path = rounded_path(path_pts, BEND_FRAC * cell);
    std::vector<Pt> pts;
    std::vector<float> s;
    resample(path, std::max(2.0f, cell * 0.05f), pts, s);
    if (pts.size() < 3) return sh;
    float S = s.back();
    if (S < 4.0f) return sh;

    // tangents / normals
    size_t n = pts.size();
    std::vector<Pt> tang(n), nrm(n);
    for (size_t i = 0; i < n; ++i) {
        Pt d = pts[std::min(n - 1, i + 1)] - pts[i == 0 ? 0 : i - 1];
        float l = geom::len(d);
        if (l < 1e-9f) l = 1e-9f;
        tang[i] = d * (1.0f / l);
        nrm[i] = Pt(-tang[i].y, tang[i].x);
    }

    float hl = std::min(cell * 0.62f * k, 0.55f * S);   // head length
    float hw = cell * 0.30f * k;                         // head half-width
    float w0 = cell * 0.045f * k;                        // half-width at the tail
    float w1 = cell * 0.095f * k;                        // half-width at the head base
    float s_head = std::max(S - hl * 0.78f, 1e-3f);      // the shaft runs into the head

    std::vector<Pt> left, right;
    for (size_t i = 0; i < n && s[i] <= s_head; ++i) {
        float t = std::min(1.0f, std::max(0.0f, s[i] / std::max(s_head, 1e-6f)));
        float w = w0 + (w1 - w0) * t;
        left.push_back(pts[i] + nrm[i] * w);
        right.push_back(pts[i] - nrm[i] * w);
    }
    if (left.size() < 2) return sh;
    sh.shaft = left;
    for (auto it = right.rbegin(); it != right.rend(); ++it) sh.shaft.push_back(*it);
    // rounded tail: a semicircle behind pts[0] (the exact centre of the piece's square)
    for (int i = 7; i >= 1; --i) {
        float a = 3.14159265358979f * (float)i / 8.0f;
        sh.shaft.push_back(pts[0] + (nrm[0] * std::cos(a) - tang[0] * std::sin(a)) * w0);
    }

    Pt tip = pts.back(), u = tang.back(), nn = nrm.back();
    Pt wing_l = tip - u * hl + nn * hw;
    Pt wing_r = tip - u * hl - nn * hw;
    Pt ctrl = tip - u * (hl * 0.32f);                    // concave back edge (swallow notch)
    sh.head.push_back(tip);
    sh.head.push_back(wing_l);
    for (int i = 1; i < 12; ++i) {
        float q = i / 12.0f, p = 1 - q;
        sh.head.push_back(wing_l * (p * p) + ctrl * (2 * p * q) + wing_r * (q * q));
    }
    sh.head.push_back(wing_r);
    sh.path = pts;
    sh.total_len = S;
    return sh;
}

}  // namespace arrow
