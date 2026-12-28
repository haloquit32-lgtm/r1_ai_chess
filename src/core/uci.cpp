#include "uci.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace uci {

std::optional<Info> parse_info(const std::string& line) {
    std::istringstream ss(line);
    std::vector<std::string> toks;
    std::string t;
    while (ss >> t) toks.push_back(t);
    if (toks.empty() || toks[0] != "info") return std::nullopt;
    Info info;
    for (size_t i = 1; i < toks.size();) {
        const std::string& k = toks[i];
        auto num = [&](size_t at) -> long long {
            return at < toks.size() ? std::atoll(toks[at].c_str()) : 0;
        };
        if (k == "depth") { info.depth = (int)num(i + 1); i += 2; }
        else if (k == "seldepth") { info.seldepth = (int)num(i + 1); i += 2; }
        else if (k == "multipv") { info.multipv = (int)num(i + 1); i += 2; }
        else if (k == "nodes") { info.nodes = num(i + 1); i += 2; }
        else if (k == "nps") { info.nps = num(i + 1); i += 2; }
        else if (k == "time") { info.time_ms = (int)num(i + 1); i += 2; }
        else if (k == "score") {
            if (i + 2 >= toks.size()) return std::nullopt;
            const std::string& kind = toks[i + 1];
            if (kind != "cp" && kind != "mate") return std::nullopt;
            info.has_score = true;
            info.mate = (kind == "mate");
            info.score = std::atoi(toks[i + 2].c_str());
            i += 3;
            if (i < toks.size() && (toks[i] == "lowerbound" || toks[i] == "upperbound")) ++i;
        } else if (k == "pv") {
            for (size_t j = i + 1; j < toks.size(); ++j) info.pv.push_back(toks[j]);
            break;
        } else {
            ++i;
        }
    }
    if (!info.has_score) return std::nullopt;
    return info;
}

std::pair<std::string, int> score_to_white(const Info& info, bool white_to_move) {
    int sign = white_to_move ? 1 : -1;
    return {info.mate ? "mate" : "cp", sign * info.score};
}

std::string format_score(const std::string& kind, int value_white) {
    if (kind == "mate") return value_white > 0 ? "#" + std::to_string(value_white)
                                                : "#-" + std::to_string(-value_white);
    char buf[32];
    double v = value_white / 100.0;
    std::snprintf(buf, sizeof(buf), "%+.2f", v);
    return buf;
}

}  // namespace uci
