#include "boardreader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "geom.hpp"

namespace vision {

namespace {
const char kClasses[] = ".PNBRQKpnbrqk";

float median(std::vector<float>::iterator b, std::vector<float>::iterator e) {
    size_t n = (size_t)(e - b);
    if (!n) return 0.f;
    std::nth_element(b, b + n / 2, e);
    float m = *(b + n / 2);
    if (n % 2 == 0) m = 0.5f * (m + *std::max_element(b, b + n / 2));
    return m;
}
}  // namespace

void BoardReader::cells_from_board(const img::Image& warped, int size, std::vector<uint8_t>& out) {
    img::Image small = (warped.w == 800 && warped.h == 800) ? img::resize(warped, 8 * size, 8 * size)
                                                             : img::resize(img::resize(warped, 800, 800), 8 * size, 8 * size);
    out.assign(64 * (size_t)size * size * 3, 0);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            for (int y = 0; y < size; ++y)
                for (int x = 0; x < size; ++x) {
                    const uint8_t* s = small.at(c * size + x, r * size + y);
                    uint8_t* d = &out[((size_t)(r * 8 + c) * size * size + (size_t)y * size + x) * 3];
                    d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
                }
}

std::string BoardReader::placement_from(const int labels[8][8]) {
    std::string out;
    for (int r = 0; r < 8; ++r) {
        int empty = 0;
        for (int c = 0; c < 8; ++c) {
            int k = labels[r][c];
            if (k <= 0) { ++empty; continue; }
            if (empty) { out += char('0' + empty); empty = 0; }
            out += kClasses[std::min(12, k)];
        }
        if (empty) out += char('0' + empty);
        if (r < 7) out += '/';
    }
    return out;
}

void BoardReader::rotate180(const int in[8][8], int out[8][8]) {
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) out[r][c] = in[7 - r][7 - c];
}

bool BoardReader::looks_flipped(const int labels[8][8]) {
    // white army on the top two ranks and black on the bottom two -> the board is rotated 180
    int wt = 0, wb = 0, bt = 0, bb = 0;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            int k = labels[r][c];
            bool white = k >= 1 && k <= 6, black = k >= 7;
            if (r < 2) { wt += white; bt += black; }
            if (r >= 6) { wb += white; bb += black; }
        }
    int normal = wb + bt, rotated = wt + bb;
    return rotated > normal && rotated >= 4;
}

std::vector<std::pair<int, int>> BoardReader::highlight_squares(const img::Image& warped) {
    float cols[8][8][3];
    geom::cell_colours(warped, cols);
    float med[2][3] = {{0, 0, 0}, {0, 0, 0}};
    for (int par = 0; par < 2; ++par) {
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<float> vals;
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 8; ++c)
                    if ((r + c) % 2 == par) vals.push_back(cols[r][c][ch]);
            med[par][ch] = median(vals.begin(), vals.end());
        }
    }
    std::vector<std::pair<int, int>> out;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            int par = (r + c) % 2;
            float d = 0;
            for (int ch = 0; ch < 3; ++ch) d += std::fabs(cols[r][c][ch] - med[par][ch]);
            if (d > 40.0f) out.push_back({r, c});
        }
    return out;
}

BoardRead BoardReader::read(const img::Image& warped) const {
    BoardRead br;
    const int S = cnn_.input_size();
    std::vector<uint8_t> cells;
    cells_from_board(warped, S, cells);
    std::vector<float> logits, hl_logit;
    cnn_.forward(cells.data(), 64, logits, cnn_.has_highlight_head() ? &hl_logit : nullptr);
    int raw[8][8]{};
    double conf_sum = 0;
    for (int n = 0; n < 64; ++n) {
        const float* lg = &logits[(size_t)n * 13];
        float mx = lg[0];
        for (int k = 1; k < 13; ++k) mx = std::max(mx, lg[k]);
        double sum = 0;
        int best = 0;
        float bestv = -1e9f;
        for (int k = 0; k < 13; ++k) {
            float e = std::exp(lg[k] - mx);
            sum += e;
            br.prob[n / 8][n % 8][k] = (float)e;
            if (e > bestv) { bestv = e; best = k; }
        }
        for (int k = 0; k < 13; ++k) br.prob[n / 8][n % 8][k] = (float)(br.prob[n / 8][n % 8][k] / sum);
        raw[n / 8][n % 8] = best;
        conf_sum += bestv / sum;
    }
    br.conf = (float)(conf_sum / 64.0);
    br.flipped = looks_flipped(raw);
    if (br.flipped) rotate180(raw, br.labels);
    else std::memcpy(br.labels, raw, sizeof(raw));

    // --- side to move + the move itself from the site's last-move highlight (v3.6
    // cnn_vision._turn_from_highlight / _move_from_highlight). The site tints exactly two
    // squares: `from` (now empty) and `to` (the piece that just moved sits there).
    // (1) the colour heuristic needs exactly two tinted squares; (2) otherwise the network's
    // highlight head, only when it is sure about BOTH squares (v3.6 read_labels)
    std::vector<std::pair<int, int>> hl = highlight_squares(warped);
    if (hl.size() != 2 && hl_logit.size() == 64) {
        int i0 = -1, i1 = -1;
        for (int i = 0; i < 64; ++i) {
            float v = hl_logit[(size_t)i];
            if (i0 < 0 || v > hl_logit[(size_t)i0]) { i1 = i0; i0 = i; }
            else if (i1 < 0 || v > hl_logit[(size_t)i1]) { i1 = i; }
        }
        if (i1 >= 0 && hl_logit[(size_t)i1] > 0.5f && hl.size() != 2)
            hl = {{i0 / 8, i0 % 8}, {i1 / 8, i1 % 8}};
    }
    if (hl.size() == 2) {
        int occupied = 0, first = 0, second = 0;
        for (auto& rc : hl) {
            int k = raw[rc.first][rc.second];
            if (k) {
                if (!occupied) first = k;
                else second = k;
                ++occupied;
            }
        }
        int k = 0;
        if (occupied == 1) k = first;
        else if (occupied == 2 && (first <= 6) == (second <= 6)) k = first;   // castling: king + rook
        if (k) {
            br.turn = (k <= 6) ? "b" : "w";
            br.turn_known = true;
        }
        // the move (from -> to) in board orientation: labels are canonical after the flip,
        // so the highlight cells are rotated the same way
        auto canon = [&](std::pair<int, int> rc) {
            return br.flipped ? std::make_pair(7 - rc.first, 7 - rc.second) : rc;
        };
        auto name_of = [](std::pair<int, int> rc) {
            int r = rc.first, c = rc.second;      // row 0 = rank 8
            return std::string(1, char('a' + c)) + std::string(1, char('8' - r));
        };
        std::vector<std::pair<int, int>> occ, emp;
        for (auto& rc : hl) {
            auto c = canon(rc);
            (br.labels[c.first][c.second] ? occ : emp).push_back(c);
        }
        if (occ.size() == 1 && emp.size() == 1) {
            br.last_move = name_of(emp[0]) + name_of(occ[0]);
        } else if (occ.size() == 2) {
            int k0 = br.labels[occ[0].first][occ[0].second];
            int k1 = br.labels[occ[1].first][occ[1].second];
            if ((k0 <= 6) == (k1 <= 6)) {
                int ki = (k0 == 6 || k0 == 12) ? 0 : ((k1 == 6 || k1 == 12) ? 1 : -1);
                if (ki >= 0) {
                    auto to = occ[ki];
                    int f = to.second;                       // file 0..7
                    if (f == 2 || f == 6) {                  // castling: king came from e1/e8
                        std::string from = std::string(1, 'e') + std::string(1, char('8' - to.first));
                        br.last_move = from + name_of(to);
                    }
                }
            }
        }
    }
    br.placement = placement_from(br.labels);
    return br;
}

}  // namespace vision
