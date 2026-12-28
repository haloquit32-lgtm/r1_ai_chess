// select_region.hpp — full-screen dimmed window: drag a rectangle, Esc cancels.
#pragma once

#include "win_util.hpp"

namespace win {

struct RegionResult {
    bool ok = false;
    RECT rect{};       // screen coordinates
};

// Covers the virtual screen (vx, vy, vw, vh); blocks until the user finishes or presses Esc.
RegionResult select_region(HINSTANCE inst, int vx, int vy, int vw, int vh);

}  // namespace win
