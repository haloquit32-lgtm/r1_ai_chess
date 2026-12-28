// chess.hpp — small self-contained chess rules for the C++ rewrite (no external libs).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace chess {

constexpr int WHITE = 0;
constexpr int BLACK = 1;
constexpr int NONE = 0;
constexpr int PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6;

constexpr int CASTLE_WK = 1, CASTLE_WQ = 2, CASTLE_BK = 4, CASTLE_BQ = 8;

// Squares: 0 = a1, 1 = b1, ..., 63 = h8 (file = sq & 7, rank = sq >> 3).
inline int file_of(int sq) { return sq & 7; }
inline int rank_of(int sq) { return sq >> 3; }
inline int make_square(int file, int rank) { return rank * 8 + file; }
inline bool on_board(int sq) { return sq >= 0 && sq < 64; }

// Piece encoding: 0 empty, 1..6 white P,N,B,R,Q,K, 9..14 black P,N,B,R,Q,K.
inline int make_piece(int color, int type) { return type + (color == BLACK ? 8 : 0); }
inline int piece_color(int p) { return (p & 8) ? BLACK : WHITE; }
inline int piece_type(int p) { return p & 7; }

std::string square_name(int sq);                 // "e4"
int parse_square(const std::string& s);          // -1 when invalid

struct Move {
    int from = -1;
    int to = -1;
    int promo = 0;      // piece type for promotions, 0 otherwise
    bool operator==(const Move& o) const { return from == o.from && to == o.to && promo == o.promo; }
};

struct Board {
    int8_t p[64]{};         // 0..14
    int turn = WHITE;
    int castling = 0;       // CASTLE_* mask
    int ep = -1;            // en-passant target square or -1
    int halfmove = 0;
    int fullmove = 1;

    static Board from_fen(const std::string& fen, bool* ok = nullptr);
    std::string fen() const;

    bool attacked(int sq, int by_color) const;
    bool in_check(int color) const;
    int king_square(int color) const;

    std::vector<Move> legal_moves() const;
    void apply_unchecked(const Move& m);        // apply without legality check
    bool is_legal(const Move& m) const;       // legal for the side to move
    Board after(const Move& m) const;         // assumes legal
    bool apply(const Move& m);                // legal check + apply in place
    Move parse_uci(const std::string& uci) const;   // {-1,-1,0} if not legal
    std::string move_uci(const Move& m) const;

    bool is_checkmate() const;
    bool is_stalemate() const;
    bool is_insufficient_material() const;
    bool is_draw_material() const { return is_insufficient_material(); }
    bool valid() const;                       // one king each, pawns not on rank 1/8, ...
    bool position_ok() const;                 // one king each, pawns not on rank 1/8 (turn not checked)
    bool live_game() const;                   // a real game is on: not the start setup, not over
    static const char* start_placement();     // "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    static Board from_placement(const std::string& placement, const std::string& turn);  // castling rights inferred
    std::string status() const;               // "", "check", "checkmate", "stalemate", "draw", "invalid"
    bool game_over() const;
};

}  // namespace chess
