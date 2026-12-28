// engine_lines.hpp — keeps the latest analysis lines per MultiPV index.
#pragma once

#include <vector>

#include "uci.hpp"

namespace engine {

class Lines {
public:
    void start_search() { lines_.clear(); }
    void on_info(const uci::Info& info);
    // sorted by multipv (1..N)
    const std::vector<uci::Info>& lines() const { return lines_; }
    bool empty() const { return lines_.empty(); }

private:
    std::vector<uci::Info> lines_;
};

}  // namespace engine
