// chess.cpp — FEN, attack detection, legal move generation (simple and correct; speed is fine
// for one board read per second, no perft tricks needed).
#include "chess.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace chess {

namespace {
const int KNIGHT_D[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
const int KING_D[8][2] = {{0, 1}, {1, 1}, {1, 0}, {1, -1}, {0, -1}, {-1, -1}, {-1, 0}, {-1, 1}};
const int BISHOP_D[4][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};
const int ROOK_D[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
}  // namespace

std::string square_name(int sq) {
    if (sq < 0 || sq > 63) return "??";
    return std::string(1, char('a' + file_of(sq))) + std::string(1, char('1' + rank_of(sq)));
}

int parse_square(const std::string& s) {
    if (s.size() < 2) return -1;
    int f = s[0] - 'a', r = s[1] - '1';
    if (f < 0 || f > 7 || r < 0 || r > 7) return -1;
    return make_square(f, r);
}

Board Board::from_fen(const std::string& fen, bool* ok) {
    Board b;
    bool good = false;
    do {
        std::istringstream ss(fen);
        std::string placement, side, castle, eps;
        if (!(ss >> placement >> side >> castle >> eps)) break;
        std::fill(std::begin(b.p), std::end(b.p), (int8_t)0);
        int rank = 7, file = 0;
        for (char c : placement) {
            if (c == '/') {
                if (file != 8) break;
                --rank; file = 0;
                if (rank < 0) break;
            } else if (c >= '1' && c <= '8') {
                file += c - '0';
            } else {
                int t = 0;
                switch (std::toupper((unsigned char)c)) {
                    case 'P': t = PAWN; break;
                    case 'N': t = KNIGHT; break;
                    case 'B': t = BISHOP; break;
                    case 'R': t = ROOK; break;
                    case 'Q': t = QUEEN; break;
                    case 'K': t = KING; break;
                    default: t = 0;
                }
                if (!t || file > 7 || rank < 0) break;
                int col = std::isupper((unsigned char)c) ? WHITE : BLACK;
                b.p[make_square(file, rank)] = (int8_t)make_piece(col, t);
                ++file;
            }
        }
        if (rank != 0 || file != 8) break;
        b.turn = (side == "b") ? BLACK : WHITE;
        b.castling = 0;
        if (castle.find('K') != std::string::npos) b.castling |= CASTLE_WK;
        if (castle.find('Q') != std::string::npos) b.castling |= CASTLE_WQ;
        if (castle.find('k') != std::string::npos) b.castling |= CASTLE_BK;
        if (castle.find('q') != std::string::npos) b.castling |= CASTLE_BQ;
        b.ep = (eps.size() == 2) ? parse_square(eps) : -1;
        b.halfmove = 0; b.fullmove = 1;
        ss >> b.halfmove >> b.fullmove;
        good = true;
    } while (false);
    if (ok) *ok = good;
    return b;
}

std::string Board::fen() const {
    std::string out;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int pc = p[make_square(f, r)];
            if (!pc) { ++empty; continue; }
            if (empty) { out += char('0' + empty); empty = 0; }
            const char* sym = " PNBRQK";
            char c = sym[piece_type(pc)];
            out += (piece_color(pc) == WHITE) ? c : (char)std::tolower(c);
        }
        if (empty) out += char('0' + empty);
        if (r) out += '/';
    }
    out += ' ';
    out += turn == WHITE ? 'w' : 'b';
    out += ' ';
    if (!castling) out += '-';
    else {
        if (castling & CASTLE_WK) out += 'K';
        if (castling & CASTLE_WQ) out += 'Q';
        if (castling & CASTLE_BK) out += 'k';
        if (castling & CASTLE_BQ) out += 'q';
    }
    out += ' ';
    out += (ep >= 0) ? square_name(ep) : "-";
    out += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
    return out;
}

int Board::king_square(int color) const {
    int k = make_piece(color, KING);
    for (int s = 0; s < 64; ++s)
        if (p[s] == k) return s;
    return -1;
}

bool Board::attacked(int sq, int by) const {
    int f = file_of(sq), r = rank_of(sq);
    // pawns: a white pawn attacks diagonally up (toward higher ranks)
    int pr = r + (by == WHITE ? -1 : 1);
    int pawn = make_piece(by, PAWN);
    for (int df : {-1, 1}) {
        int nf = f + df;
        if (nf >= 0 && nf < 8 && pr >= 0 && pr < 8 && p[make_square(nf, pr)] == pawn) return true;
    }
    int kn = make_piece(by, KNIGHT);
    for (auto& d : KNIGHT_D) {
        int nf = f + d[0], nr = r + d[1];
        if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8 && p[make_square(nf, nr)] == kn) return true;
    }
    int kg = make_piece(by, KING);
    for (auto& d : KING_D) {
        int nf = f + d[0], nr = r + d[1];
        if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8 && p[make_square(nf, nr)] == kg) return true;
    }
    int bq1 = make_piece(by, BISHOP), q = make_piece(by, QUEEN);
    for (auto& d : BISHOP_D) {
        for (int nf = f + d[0], nr = r + d[1]; nf >= 0 && nf < 8 && nr >= 0 && nr < 8; nf += d[0], nr += d[1]) {
            int pc = p[make_square(nf, nr)];
            if (!pc) continue;
            if (pc == bq1 || pc == q) return true;
            break;
        }
    }
    int rq = make_piece(by, ROOK);
    for (auto& d : ROOK_D) {
        for (int nf = f + d[0], nr = r + d[1]; nf >= 0 && nf < 8 && nr >= 0 && nr < 8; nf += d[0], nr += d[1]) {
            int pc = p[make_square(nf, nr)];
            if (!pc) continue;
            if (pc == rq || pc == q) return true;
            break;
        }
    }
    return false;
}

bool Board::in_check(int color) const {
    int k = king_square(color);
    return k >= 0 && attacked(k, color ^ 1);
}

namespace {

void add_pawn_moves(const Board& b, std::vector<Move>& out, int from) {
    int col = b.turn;
    int dir = col == WHITE ? 1 : -1;
    int start_rank = col == WHITE ? 1 : 6;
    int promo_rank = col == WHITE ? 7 : 0;
    int f = file_of(from), r = rank_of(from);
    int one = make_square(f, r + dir);
    if (r + dir >= 0 && r + dir < 8 && !b.p[one]) {
        if (r + dir == promo_rank) {
            for (int t : {QUEEN, ROOK, BISHOP, KNIGHT}) out.push_back({from, one, t});
        } else {
            out.push_back({from, one, 0});
            if (r == start_rank) {
                int two = make_square(f, r + 2 * dir);
                if (!b.p[two]) out.push_back({from, two, 0});
            }
        }
    }
    for (int df : {-1, 1}) {
        int nf = f + df, nr = r + dir;
        if (nf < 0 || nf > 7 || nr < 0 || nr > 7) continue;
        int to = make_square(nf, nr);
        int pc = b.p[to];
        bool capture = pc && piece_color(pc) != col;
        bool en_passant = (!pc && to == b.ep);
        if (!capture && !en_passant) continue;
        if (nr == promo_rank) {
            for (int t : {QUEEN, ROOK, BISHOP, KNIGHT}) out.push_back({from, to, t});
        } else {
            out.push_back({from, to, 0});
        }
    }
}

void add_step_moves(const Board& b, std::vector<Move>& out, int from, const int (*dirs)[2], int n) {
    int f = file_of(from), r = rank_of(from);
    int col = b.turn;
    for (int i = 0; i < n; ++i) {
        int nf = f + dirs[i][0], nr = r + dirs[i][1];
        if (nf < 0 || nf > 7 || nr < 0 || nr > 7) continue;
        int to = make_square(nf, nr);
        int pc = b.p[to];
        if (pc && piece_color(pc) == col) continue;
        out.push_back({from, to, 0});
    }
}

void add_slide_moves(const Board& b, std::vector<Move>& out, int from, const int (*dirs)[2], int n) {
    int f = file_of(from), r = rank_of(from);
    int col = b.turn;
    for (int i = 0; i < n; ++i) {
        for (int nf = f + dirs[i][0], nr = r + dirs[i][1]; nf >= 0 && nf < 8 && nr >= 0 && nr < 8;
             nf += dirs[i][0], nr += dirs[i][1]) {
            int to = make_square(nf, nr);
            int pc = b.p[to];
            if (pc && piece_color(pc) == col) break;
            out.push_back({from, to, 0});
            if (pc) break;
        }
    }
}

}  // namespace

std::vector<Move> Board::legal_moves() const {
    std::vector<Move> pseudo, legal;
    int col = turn, opp = col ^ 1;
    pseudo.reserve(64);
    for (int s = 0; s < 64; ++s) {
        int pc = p[s];
        if (!pc || piece_color(pc) != col) continue;
        switch (piece_type(pc)) {
            case PAWN: add_pawn_moves(*this, pseudo, s); break;
            case KNIGHT: add_step_moves(*this, pseudo, s, KNIGHT_D, 8); break;
            case KING: add_step_moves(*this, pseudo, s, KING_D, 8); break;
            case BISHOP: add_slide_moves(*this, pseudo, s, BISHOP_D, 4); break;
            case ROOK: add_slide_moves(*this, pseudo, s, ROOK_D, 4); break;
            case QUEEN:
                add_slide_moves(*this, pseudo, s, BISHOP_D, 4);
                add_slide_moves(*this, pseudo, s, ROOK_D, 4);
                break;
            default: break;
        }
    }
    // castling
    if (col == WHITE && !attacked(4, BLACK)) {
        if ((castling & CASTLE_WK) && !p[5] && !p[6] && p[7] == make_piece(WHITE, ROOK) && p[4] == make_piece(WHITE, KING)
            && !attacked(5, BLACK) && !attacked(6, BLACK))
            pseudo.push_back({4, 6, 0});
        if ((castling & CASTLE_WQ) && !p[3] && !p[2] && !p[1] && p[0] == make_piece(WHITE, ROOK) && p[4] == make_piece(WHITE, KING)
            && !attacked(3, BLACK) && !attacked(2, BLACK))
            pseudo.push_back({4, 2, 0});
    }
    if (col == BLACK && !attacked(60, WHITE)) {
        if ((castling & CASTLE_BK) && !p[61] && !p[62] && p[63] == make_piece(BLACK, ROOK) && p[60] == make_piece(BLACK, KING)
            && !attacked(61, WHITE) && !attacked(62, WHITE))
            pseudo.push_back({60, 62, 0});
        if ((castling & CASTLE_BQ) && !p[59] && !p[58] && !p[57] && p[56] == make_piece(BLACK, ROOK) && p[60] == make_piece(BLACK, KING)
            && !attacked(59, WHITE) && !attacked(58, WHITE))
            pseudo.push_back({60, 58, 0});
    }
    for (const Move& m : pseudo) {
        Board nb = *this;
        nb.apply_unchecked(m);
        int k = nb.king_square(col);
        if (k >= 0 && !nb.attacked(k, opp)) legal.push_back(m);
    }
    return legal;
}

void Board::apply_unchecked(const Move& m) {
    int pc = p[m.from];
    int col = turn, opp = col ^ 1;
    bool capture = p[m.to] != 0;
    p[m.from] = 0;
    if (piece_type(pc) == PAWN && m.to == ep && !p[m.to] && file_of(m.from) != file_of(m.to)) {
        p[make_square(file_of(m.to), rank_of(m.from))] = 0;      // en-passant capture
        capture = true;
    }
    p[m.to] = (int8_t)(m.promo ? make_piece(col, m.promo) : pc);
    // castling rook
    if (piece_type(pc) == KING) {
        int d = file_of(m.to) - file_of(m.from);
        if (std::abs(d) == 2) {
            int r = rank_of(m.from);
            if (d > 0) { p[make_square(5, r)] = p[make_square(7, r)]; p[make_square(7, r)] = 0; }
            else { p[make_square(3, r)] = p[make_square(0, r)]; p[make_square(0, r)] = 0; }
        }
        castling &= col == WHITE ? ~(CASTLE_WK | CASTLE_WQ) : ~(CASTLE_BK | CASTLE_BQ);
    }
    if (piece_type(pc) == ROOK) {
        if (m.from == 0) castling &= ~CASTLE_WQ;
        if (m.from == 7) castling &= ~CASTLE_WK;
        if (m.from == 56) castling &= ~CASTLE_BQ;
        if (m.from == 63) castling &= ~CASTLE_BK;
    }
    if (m.to == 0) castling &= ~CASTLE_WQ;
    if (m.to == 7) castling &= ~CASTLE_WK;
    if (m.to == 56) castling &= ~CASTLE_BQ;
    if (m.to == 63) castling &= ~CASTLE_BK;
    // en-passant target
    ep = -1;
    if (piece_type(pc) == PAWN && std::abs(rank_of(m.to) - rank_of(m.from)) == 2)
        ep = make_square(file_of(m.from), (rank_of(m.from) + rank_of(m.to)) / 2);
    halfmove = (piece_type(pc) == PAWN || capture) ? 0 : halfmove + 1;
    if (col == BLACK) ++fullmove;
    turn = opp;
}

bool Board::is_legal(const Move& m) const {
    for (const Move& lm : legal_moves())
        if (lm == m) return true;
    return false;
}

bool Board::apply(const Move& m) {
    if (!is_legal(m)) return false;
    apply_unchecked(m);
    return true;
}

Board Board::after(const Move& m) const {
    Board nb = *this;
    nb.apply_unchecked(m);
    return nb;
}

Move Board::parse_uci(const std::string& uci) const {
    if (uci.size() < 4) return {};
    int from = parse_square(uci.substr(0, 2));
    int to = parse_square(uci.substr(2, 2));
    int promo = 0;
    if (uci.size() >= 5) {
        char c = (char)std::tolower((unsigned char)uci[4]);
        promo = c == 'q' ? QUEEN : c == 'r' ? ROOK : c == 'b' ? BISHOP : c == 'n' ? KNIGHT : 0;
    }
    for (const Move& m : legal_moves())
        if (m.from == from && m.to == to && m.promo == promo) return m;
    return {};
}

std::string Board::move_uci(const Move& m) const {
    std::string s = square_name(m.from) + square_name(m.to);
    if (m.promo) {
        const char* t = " nbrqk";
        s += t[m.promo];
    }
    return s;
}

bool Board::is_checkmate() const { return in_check(turn) && legal_moves().empty(); }
bool Board::is_stalemate() const { return !in_check(turn) && legal_moves().empty(); }

bool Board::is_insufficient_material() const {
    int minors = 0;
    for (int s = 0; s < 64; ++s) {
        int pc = p[s];
        if (!pc) continue;
        int t = piece_type(pc);
        if (t == PAWN || t == ROOK || t == QUEEN) return false;
        if (t == KNIGHT || t == BISHOP) ++minors;
    }
    return minors <= 1;
}

bool Board::valid() const {
    int wk = 0, bk = 0;
    for (int s = 0; s < 64; ++s) {
        int pc = p[s];
        if (!pc) continue;
        int t = piece_type(pc);
        if (t == KING) (piece_color(pc) == WHITE ? wk : bk)++;
        if (t == PAWN && (rank_of(s) == 0 || rank_of(s) == 7)) return false;
    }
    if (wk != 1 || bk != 1) return false;
    if (in_check(turn ^ 1)) return false;      // the side that just moved is in check: illegal
    return true;
}

bool Board::game_over() const {
    if (!valid()) return true;
    if (legal_moves().empty()) return true;
    return is_insufficient_material();
}

const char* Board::start_placement() { return "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"; }

bool Board::position_ok() const {
    int wk = 0, bk = 0;
    for (int s = 0; s < 64; ++s) {
        int pc = p[s];
        if (!pc) continue;
        int t = piece_type(pc);
        if (t == KING) (piece_color(pc) == WHITE ? wk : bk)++;
        if (t == PAWN && (rank_of(s) == 0 || rank_of(s) == 7)) return false;
    }
    return wk == 1 && bk == 1;
}

Board Board::from_placement(const std::string& placement, const std::string& turn) {
    Board b = from_fen(placement + " " + (turn == "b" ? "b" : "w") + " - - 0 1");
    // castling rights are inferred from the board itself: king and rook on their home squares
    b.castling = 0;
    if (b.p[4] == make_piece(WHITE, KING)) {
        if (b.p[7] == make_piece(WHITE, ROOK)) b.castling |= CASTLE_WK;
        if (b.p[0] == make_piece(WHITE, ROOK)) b.castling |= CASTLE_WQ;
    }
    if (b.p[60] == make_piece(BLACK, KING)) {
        if (b.p[63] == make_piece(BLACK, ROOK)) b.castling |= CASTLE_BK;
        if (b.p[56] == make_piece(BLACK, ROOK)) b.castling |= CASTLE_BQ;
    }
    return b;
}

bool Board::live_game() const {
    if (!position_ok()) return false;
    std::string f = fen();
    std::string placement = f.substr(0, f.find(' '));
    if (placement == start_placement()) return false;     // the initial setup: no move made yet
    if (is_insufficient_material()) return false;          // dead draw (K vs K, K+N vs K ...)
    if (legal_moves().empty()) return false;               // checkmate or stalemate
    Board other = *this;
    other.turn ^= 1;
    if (other.legal_moves().empty()) return false;         // the side that just moved has no legal reply
    return true;
}

std::string Board::status() const {
    if (!position_ok()) return "invalid";
    if (in_check(turn)) return legal_moves().empty() ? "checkmate" : "check";
    if (legal_moves().empty()) return "stalemate";
    if (is_insufficient_material()) return "draw";
    return "";
}

}  // namespace chess
