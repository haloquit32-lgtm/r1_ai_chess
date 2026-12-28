#include "hotkeys.hpp"

#include "core/config.hpp"

namespace win {

bool register_hotkey(HWND hwnd, int id, const std::string& text) {
    int vk = 0, mods = 0;
    if (!cfg::parse_hotkey(text, vk, mods)) return false;
    UINT m = 0;
    if (mods & 1) m |= MOD_CONTROL;
    if (mods & 2) m |= MOD_ALT;
    if (mods & 4) m |= MOD_SHIFT;
    return RegisterHotKey(hwnd, id, m | MOD_NOREPEAT, (UINT)vk) != 0;
}

void unregister_hotkeys(HWND hwnd) {
    for (int id = 1; id <= 10; ++id) UnregisterHotKey(hwnd, id);
}

}  // namespace win
