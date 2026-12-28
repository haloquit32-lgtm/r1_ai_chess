#include "config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace cfg {

namespace {
std::string trim(std::string s) {
    while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
    return s;
}
std::string upper(std::string s) {
    for (char& c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}
int to_int(const std::string& s, int def) {
    if (s.empty()) return def;
    return std::atoi(s.c_str());
}
}  // namespace

Settings defaults() { return Settings{}; }

Settings load(const std::string& path) {
    Settings s;
    std::ifstream f(path);
    if (!f) return s;
    std::string line, section;
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        if (line.front() == '[' && line.back() == ']') { section = line.substr(1, line.size() - 2); continue; }
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
        if (section == "engine") {
            if (k == "path") s.engine.path = v;
            else if (k == "threads") s.engine.threads = to_int(v, s.engine.threads);
            else if (k == "hash") s.engine.hash_mb = to_int(v, s.engine.hash_mb);
            else if (k == "multipv") s.engine.multipv = to_int(v, s.engine.multipv);
            else if (k == "depth") s.engine.depth = to_int(v, s.engine.depth);
            else if (k == "movetime") s.engine.movetime_ms = to_int(v, s.engine.movetime_ms);
            else if (k == "skill") s.engine.skill = to_int(v, s.engine.skill);
        } else if (section == "hotkeys") {
            if (k == "toggle_overlay") s.hotkeys.toggle_overlay = v;
            else if (k == "toggle_arrows") s.hotkeys.toggle_arrows = v;
            else if (k == "toggle_bar") s.hotkeys.toggle_bar = v;
            else if (k == "select_board") s.hotkeys.select_board = v;
            else if (k == "reanalyze") s.hotkeys.reanalyze = v;
            else if (k == "quit") s.hotkeys.quit_app = v;
        } else if (section == "board") {
            if (k == "bbox") {
                int b[4] = {0, 0, 0, 0};
                if (std::sscanf(v.c_str(), "%d,%d,%d,%d", &b[0], &b[1], &b[2], &b[3]) == 4)
                    for (int i = 0; i < 4; ++i) s.bbox[i] = b[i];
            }
        } else if (section == "display") {
            if (k == "arrows") s.show_arrows = v != "0";
            else if (k == "bar") s.show_bar = v != "0";
            else if (k == "gamecheck") s.game_check = v != "0";
        }
    }
    s.engine.threads = std::max(1, std::min(64, s.engine.threads));
    s.engine.hash_mb = std::max(16, s.engine.hash_mb);
    s.engine.multipv = std::max(1, std::min(5, s.engine.multipv));
    s.engine.skill = std::max(0, std::min(20, s.engine.skill));
    s.engine.movetime_ms = std::max(50, s.engine.movetime_ms);
    s.engine.depth = std::max(0, s.engine.depth);
    return s;
}

bool save(const std::string& path, const Settings& s) {
    std::ofstream f(path, std::ios::trunc);
    if (!f) return false;
    f << "; r1chess AI settings\n[engine]\n";
    f << "path=" << s.engine.path << "\n";
    f << "threads=" << s.engine.threads << "\n";
    f << "hash=" << s.engine.hash_mb << "\n";
    f << "multipv=" << s.engine.multipv << "\n";
    f << "depth=" << s.engine.depth << "\n";
    f << "movetime=" << s.engine.movetime_ms << "\n";
    f << "skill=" << s.engine.skill << "\n";
    f << "[hotkeys]\n";
    f << "toggle_overlay=" << s.hotkeys.toggle_overlay << "\n";
    f << "toggle_arrows=" << s.hotkeys.toggle_arrows << "\n";
    f << "toggle_bar=" << s.hotkeys.toggle_bar << "\n";
    f << "select_board=" << s.hotkeys.select_board << "\n";
    f << "reanalyze=" << s.hotkeys.reanalyze << "\n";
    f << "quit=" << s.hotkeys.quit_app << "\n";
    f << "[board]\nbbox=" << s.bbox[0] << "," << s.bbox[1] << "," << s.bbox[2] << "," << s.bbox[3] << "\n";
    f << "[display]\narrows=" << (s.show_arrows ? 1 : 0) << "\nbar=" << (s.show_bar ? 1 : 0) << "\ngamecheck=" << (s.game_check ? 1 : 0) << "\n";
    return (bool)f;
}

bool parse_hotkey(const std::string& text, int& vk, int& mods) {
    vk = 0; mods = 0;
    std::string up = upper(text);
    std::stringstream ss(up);
    std::string tok;
    while (std::getline(ss, tok, '+')) {
        tok = trim(tok);
        if (tok.empty()) continue;
        if (tok == "CTRL" || tok == "CONTROL") mods |= 1;
        else if (tok == "ALT") mods |= 2;
        else if (tok == "SHIFT") mods |= 4;
        else if (tok.size() >= 2 && tok[0] == 'F' && std::isdigit((unsigned char)tok[1])) {
            int n = std::atoi(tok.c_str() + 1);
            if (n >= 1 && n <= 24) vk = 0x70 + (n - 1);
        } else if (tok.size() == 1 && ((tok[0] >= 'A' && tok[0] <= 'Z') || (tok[0] >= '0' && tok[0] <= '9'))) {
            vk = (int)(unsigned char)tok[0];
        } else if (tok == "SPACE") vk = 0x20;
        else if (tok == "ESC" || tok == "ESCAPE") vk = 0x1B;
        else if (tok == "HOME") vk = 0x24;
        else if (tok == "END") vk = 0x23;
        else if (tok == "INSERT" || tok == "INS") vk = 0x2D;
        else if (tok == "DELETE" || tok == "DEL") vk = 0x2E;
        else if (tok == "PAUSE") vk = 0x13;
        else if (tok == "SCROLLLOCK") vk = 0x91;
    }
    return vk != 0;
}

std::string hotkey_name(int vk, int mods) {
    std::string out;
    if (mods & 1) out += "Ctrl+";
    if (mods & 2) out += "Alt+";
    if (mods & 4) out += "Shift+";
    if (vk >= 0x70 && vk <= 0x87) out += "F" + std::to_string(vk - 0x70 + 1);
    else if (vk >= 'A' && vk <= 'Z') out += (char)vk;
    else if (vk >= '0' && vk <= '9') out += (char)vk;
    else if (vk == 0x20) out += "Space";
    else if (vk == 0x1B) out += "Esc";
    else out += "VK" + std::to_string(vk);
    return out;
}

std::vector<std::string> engine_option_commands(const EngineBinds& b) {
    std::vector<std::string> c;
    c.push_back("setoption name Threads value " + std::to_string(b.threads));
    c.push_back("setoption name Hash value " + std::to_string(b.hash_mb));
    c.push_back("setoption name MultiPV value " + std::to_string(b.multipv));
    c.push_back("setoption name Skill Level value " + std::to_string(b.skill));
    return c;
}

}  // namespace cfg
