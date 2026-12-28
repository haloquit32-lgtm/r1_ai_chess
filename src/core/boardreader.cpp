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
    std::vector<float> logits;
    cnn_.forward(cells.data(), 64, logits, nullptr);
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

    // side to move from the site's last-move highlight: the piece that just moved tells whose
    // move it was; one piece on two tinted squares -> the other colour moves now.
    auto hl = highlight_squares(warped);
    if (hl.size() == 2) {
        int occupied = 0, last = 0;
        for (auto& rc : hl) {
            int k = raw[rc.first][rc.second];
            if (k) { ++occupied; last = k; }
        }
        if (occupied == 1) br.turn = (last <= 6) ? "b" : "w";
    }
    br.placement = placement_from(br.labels);
    return br;
}

}  // namespace vision
