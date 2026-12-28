// config.hpp — settings file (chessvlm.ini): overlay switches and the board area.
// No engine binds and no editable hotkeys: the engine runs with fixed defaults and the
// hotkeys are fixed; everything the overlay draws is on by default.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace cfg {

struct EngineBinds {        // fixed defaults, not user-configurable (no binds)
    std::string path;       // Stockfish executable
    int threads = 1;
    int hash_mb = 64;
    int multipv = 1;
    int depth = 0;          // 0 = no depth limit
    int movetime_ms = 800;
    int skill = 20;         // 0..20
};

struct Hotkeys {            // fixed defaults, not editable in the launcher
    std::string toggle_overlay = "F1";
    std::string toggle_arrows = "F2";
    std::string toggle_bar = "F3";
    std::string select_board = "F8";
    std::string reanalyze = "F5";
    std::string quit_app = "F9";
};

struct Settings {
    EngineBinds engine;
    Hotkeys hotkeys;
    int bbox[4] = {0, 0, 0, 0};      // manual board rectangle; all zero = auto-detect
    bool show_arrows = true;
    bool show_bar = true;
    bool game_check = true;          // arrows only while a real game is in progress
    std::string lang = "en";         // English only since v4.0 (kept for config compatibility)
};

Settings defaults();
Settings load(const std::string& path);
bool save(const std::string& path, const Settings& s);

// "F8", "Ctrl+F8", "Shift+Q" -> virtual key code (VK_*) and modifiers mask (1 Ctrl, 2 Alt, 4 Shift)
bool parse_hotkey(const std::string& text, int& vk, int& mods);
std::string hotkey_name(int vk, int mods);

// UCI commands for the engine binds ("setoption name Threads value 4" ...)
std::vector<std::string> engine_option_commands(const EngineBinds& b);

}  // namespace cfg
