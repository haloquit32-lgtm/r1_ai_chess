#include "tracker.hpp"

#include <algorithm>
#include <climits>
#include <set>

#include "boardfind.hpp"

namespace app {

std::string placement_of(const chess::Board& b) {
    std::string f = b.fen();
    size_t sp = f.find(' ');
    return sp == std::string::npos ? f : f.substr(0, sp);
}

namespace {

// A legal move of `from` whose resulting placement equals `target`.
std::optional<chess::Board> single_move(const chess::Board& from, const std::string& target) {
    for (const chess::Move& mv : from.legal_moves()) {
        chess::Board a = from.after(mv);
        if (placement_of(a) == target) return a;
    }
    return std::nullopt;
}

// O-O / O-O-O applied to `b` (the castling right of the rook is granted on the fly)
bool castling_after(const chess::Board& b, int to_file, chess::Board& out) {
    int rank = b.turn == chess::WHITE ? 0 : 7;
    int king = chess::make_square(4, rank);
    if (b.p[king] != chess::make_piece(b.turn, chess::KING)) return false;
    chess::Board c = b;
    if (to_file == 6) c.castling |= (b.turn == chess::WHITE ? chess::CASTLE_WK : chess::CASTLE_BK);
    else if (to_file == 2) c.castling |= (b.turn == chess::WHITE ? chess::CASTLE_WQ : chess::CASTLE_BQ);
    else return false;
    chess::Move mv{king, chess::make_square(to_file, rank), 0};
    if (!c.is_legal(mv)) return false;
    out = c.after(mv);
    return true;
}

// The highlighted move (from+to) leading to `target`: on the board itself, or after one
// extra legal move (a frame was missed between two fast moves).
std::optional<chess::Board> move_by_highlight(const chess::Board& b, const std::string& target,
                                              const std::string& uci) {
    if (uci.size() < 4) return std::nullopt;
    std::string key = uci.substr(0, 4);
    auto push_matching = [&](const chess::Board& from) -> std::optional<chess::Board> {
        for (const chess::Move& mv : from.legal_moves()) {
            std::string u = from.move_uci(mv);
            if (u.size() < 4 || u.substr(0, 4) != key) continue;
            chess::Board a = from.after(mv);
            if (placement_of(a) == target) return a;
        }
        return std::nullopt;
    };
    if (auto hit = push_matching(b)) return hit;
    for (const chess::Move& m1 : b.legal_moves()) {
        chess::Board mid = b.after(m1);
        if (auto hit = push_matching(mid)) return hit;
    }
    return std::nullopt;
}

std::set<std::pair<int, int>> to_set(const std::vector<std::pair<int, int>>& v) {
    return std::set<std::pair<int, int>>(v.begin(), v.end());
}

}  // namespace

std::vector<std::pair<chess::Board, chess::Move>> castling_candidates(const chess::Board& b) {
    std::vector<std::pair<chess::Board, chess::Move>> out;
    int rank = b.turn == chess::WHITE ? 0 : 7;
    int king = chess::make_square(4, rank);
    if (b.p[king] != chess::make_piece(b.turn, chess::KING)) return out;
    for (int to_file : {6, 2}) {
        chess::Board after;
        if (castling_after(b, to_file, after))
            out.push_back({after, chess::Move{king, chess::make_square(to_file, rank), 0}});
    }
    return out;
}

std::pair<chess::Board, std::string> BoardTracker::update(const chess::Board& rec, bool turn_known,
                                                          const std::string& last_move) {
    if (!has_) {
        board_ = rec;
        has_ = true;
        last_move_uci.clear();
        return {board_, "first frame"};
    }
    const std::string target = placement_of(rec);
    if (placement_of(board_) == target) return {board_, "unchanged"};

    if (auto hit = single_move(board_, target)) {
        last_move_uci.clear();
        board_ = *hit;
        return {board_, "move"};
    }
    for (const auto& ca : castling_candidates(board_)) {
        if (placement_of(ca.first) == target) {
            last_move_uci.clear();
            board_ = ca.first;
            return {board_, "move (castling)"};
        }
    }

    // the side to move may have been a wrong guess: try the other colour
    chess::Board alt = board_;
    alt.turn ^= 1;
    if (alt.position_ok()) {
        if (auto hit = single_move(alt, target)) {
            last_move_uci.clear();
            board_ = *hit;
            return {board_, "move (side to move corrected)"};
        }
        for (const auto& ca : castling_candidates(alt)) {
            if (placement_of(ca.first) == target) {
                last_move_uci.clear();
                board_ = ca.first;
                return {board_, "move (castling, side to move corrected)"};
            }
        }
    }

    // the site's highlight names the move that was played last
    if (!last_move.empty()) {
        if (auto hit = move_by_highlight(board_, target, last_move)) {
            last_move_uci.clear();
            board_ = *hit;
            return {board_, "move (by highlight)"};
        }
    }

    // the board jumped (undo, missed moves, wrong recognition) -> trust vision
    chess::Board b = rec;
    if (!turn_known) b.turn = board_.turn;                 // no highlight: keep the known turn
    if (placement_of(b) == chess::Board::start_placement()) b.turn = chess::WHITE;
    if (!b.valid()) {
        chess::Board other = b;
        other.turn ^= 1;
        if (!other.valid()) return {board_, "invalid (position is not legal)"};
        b = other;
    }
    board_ = b;
    last_move_uci.clear();
    return {board_, "reset (no single-move transition)"};
}

std::pair<chess::Board, std::string> BoardTracker::apply_move(const chess::Move& mv) {
    if (!has_) return {board_, "invalid move"};
    if (board_.is_legal(mv)) {
        last_move_uci = board_.move_uci(mv);
        board_.apply_unchecked(mv);
        return {board_, "move"};
    }
    // castling found locally: the tracked board may not carry the rook's right
    int rank = board_.turn == chess::WHITE ? 0 : 7;
    int king = chess::make_square(4, rank);
    if (board_.p[king] == chess::make_piece(board_.turn, chess::KING) && mv.from == king &&
        (mv.to == chess::make_square(6, rank) || mv.to == chess::make_square(2, rank))) {
        chess::Board c = board_;
        c.castling |= (mv.to == chess::make_square(6, rank))
                          ? (board_.turn == chess::WHITE ? chess::CASTLE_WK : chess::CASTLE_BK)
                          : (board_.turn == chess::WHITE ? chess::CASTLE_WQ : chess::CASTLE_BQ);
        if (c.is_legal(mv)) {
            last_move_uci = c.move_uci(mv);
            c.apply_unchecked(mv);
            board_ = c;
            return {board_, "move (castling)"};
        }
    }
    return {board_, "invalid move"};
}

std::vector<std::pair<int, int>> changed_cells(const img::Image& prev, const img::Image& cur, float cell_diff) {
    float d[8][8];
    vision::cell_diffs(prev, cur, d);
    std::vector<std::pair<int, int>> out;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            if (d[r][c] > cell_diff) out.push_back({r, c});
    return out;
}

std::vector<std::pair<int, int>> move_cells(const chess::Board& b, const chess::Move& mv, bool flipped) {
    chess::Board after = b.after(mv);
    std::vector<std::pair<int, int>> out;
    for (int sq = 0; sq < 64; ++sq) {
        if (b.p[sq] == after.p[sq]) continue;
        int r = chess::rank_of(sq), f = chess::file_of(sq);
        out.push_back(flipped ? std::make_pair(r, 7 - f) : std::make_pair(7 - r, f));
    }
    return out;
}

std::optional<chess::Move> detect_simple_move(const chess::Board& b, const img::Image& prev,
                                              const img::Image& cur, bool flipped,
                                              const std::vector<std::pair<int, int>>& extra) {
    std::vector<std::pair<int, int>> changed = changed_cells(prev, cur, 8.0f);
    if (changed.empty()) return std::nullopt;
    std::set<std::pair<int, int>> ch = to_set(changed);
    std::set<std::pair<int, int>> noise = to_set(extra);

    int best_cost = INT_MAX;
    std::vector<chess::Move> best;
    auto consider = [&](const chess::Move& mv) {
        std::vector<std::pair<int, int>> mc = move_cells(b, mv, flipped);
        std::set<std::pair<int, int>> u = noise;
        u.insert(mc.begin(), mc.end());
        int cost = 0;
        for (const auto& c : u)
            if (!ch.count(c)) ++cost;
        for (const auto& c : ch)
            if (!u.count(c)) ++cost;
        if (cost < best_cost) {
            best_cost = cost;
            best = {mv};
        } else if (cost == best_cost) {
            best.push_back(mv);
        }
    };
    for (const chess::Move& mv : b.legal_moves()) consider(mv);
    if (best_cost == 0 && best.size() == 1) return best[0];
    for (const auto& ca : castling_candidates(b)) consider(ca.second);
    if (best_cost == 0 && best.size() == 1) return best[0];
    return std::nullopt;
}

}  // namespace app
