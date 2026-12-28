// hotkeys.hpp — global hotkeys registered on a window (WM_HOTKEY arrives in its queue).
#pragma once

#include <functional>
#include <string>

#include "win_util.hpp"

namespace win {

struct Hotkeys {
    static constexpr int kToggleOverlay = 1;
    static constexpr int kToggleArrows = 2;
    static constexpr int kToggleBar = 3;
    static constexpr int kSelectBoard = 4;
    static constexpr int kReanalyze = 5;
    static constexpr int kQuit = 6;
};

// Binds the hotkey text ("F1", "Ctrl+F8") to `id` on `hwnd`; returns false if the text is
// invalid or the combination is taken by another process.
bool register_hotkey(HWND hwnd, int id, const std::string& text);
void unregister_hotkeys(HWND hwnd);

}  // namespace win
