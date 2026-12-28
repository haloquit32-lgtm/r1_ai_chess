#include "engine_lines.hpp"

#include <algorithm>

namespace engine {

void Lines::on_info(const uci::Info& info) {
    int idx = std::max(1, info.multipv);
    for (auto& l : lines_) {
        if (std::max(1, l.multipv) == idx) {
            if (info.depth >= l.depth) l = info;
            return;
        }
    }
    lines_.push_back(info);
    std::sort(lines_.begin(), lines_.end(), [](const uci::Info& a, const uci::Info& b) {
        return std::max(1, a.multipv) < std::max(1, b.multipv);
    });
}

}  // namespace engine
