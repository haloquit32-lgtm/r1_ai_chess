// uci.hpp — Stockfish output parsing and score formatting.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace uci {

struct Info {
    int depth = 0;
    int seldepth = 0;
    int multipv = 1;
    long long nodes = 0;
    long long nps = 0;
    int time_ms = 0;
    bool has_score = false;
    bool mate = false;          // score kind is "mate"
    int score = 0;              // score from the engine (= side to move)
    std::vector<std::string> pv;
};

// Parses "info depth 14 ... score cp 20 ... pv e2e4 e7e5"; returns nullopt for lines
// without a score (currmove, string, upperbound-only noise is accepted as is).
std::optional<Info> parse_info(const std::string& line);

// Score in White's terms: (kind, value) where kind is "cp" or "mate".
std::pair<std::string, int> score_to_white(const Info& info, bool white_to_move);

// "+0.35", "-1.20", "#3", "#-2"
std::string format_score(const std::string& kind, int value_white);

}  // namespace uci
