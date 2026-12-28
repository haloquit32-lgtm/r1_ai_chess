// launcher.cpp — NURSULTAN CLIENT: the ChessVLM launcher (Win32 GDI, dark theme).
// Pages: HOME (launch/stop + overlay switches), ENGINE (engine binds), HOTKEYS, UPDATES
// (auto-update: check GitHub release, download the installer, verify SHA-256, run it).
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <commctrl.h>
#include <windowsx.h>

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/config.hpp"
#include "core/strings.hpp"
#include "core/version.hpp"
#include "platform/http.hpp"
#include "platform/win_util.hpp"

namespace {

using std::wstring;

const COLORREF kBg = RGB(10, 13, 18);
const COLORREF kSide = RGB(7, 10, 14);
const COLORREF kPanel = RGB(17, 22, 30);
const COLORREF kPanel2 = RGB(22, 28, 38);
const COLORREF kEdge = RGB(34, 43, 56);
const COLORREF kAccent = RGB(34, 211, 238);
const COLORREF kAccent2 = RGB(37, 99, 235);
const COLORREF kText = RGB(229, 235, 243);
const COLORREF kDim = RGB(110, 122, 138);
const COLORREF kGood = RGB(52, 211, 153);
const COLORREF kBad = RGB(248, 113, 113);

enum Page { P_HOME, P_ENGINE, P_HOTKEYS, P_UPDATES };
enum Id {
    ID_NONE = 0,
    ID_TAB_HOME = 100, ID_TAB_ENGINE, ID_TAB_HOTKEYS, ID_TAB_UPDATES,
    ID_LAUNCH = 200, ID_STOP, ID_TOGGLE_ARROWS, ID_TOGGLE_BAR, ID_SELECT_BOARD,
    ID_ENG_PATH = 300, ID_ENG_BROWSE, ID_ENG_THREADS, ID_ENG_HASH, ID_ENG_MULTIPV,
    ID_ENG_DEPTH, ID_ENG_MOVETIME, ID_ENG_SKILL,
    ID_HK_OVERLAY = 400, ID_HK_ARROWS, ID_HK_BAR, ID_HK_SELECT, ID_HK_REANALYZE, ID_HK_QUIT,
    ID_CHECK = 500, ID_INSTALL, ID_AUTOCHECK,
};
const UINT WM_UPD = WM_APP + 1;
const UINT WM_PROG = WM_APP + 2;
const UINT WM_INSTALL_DONE = WM_APP + 3;
const UINT WM_LAUNCH_EXIT = WM_APP + 4;
const int kSidebar = 236;

struct State {
    HWND hwnd = nullptr;
    HWND edit = nullptr;
    int edit_id = 0;
    HBRUSH edit_brush = nullptr;
    Page page = P_HOME;
    cfg::Settings cfg;
    std::map<int, RECT> hit;

    HFONT f_small = nullptr, f_norm = nullptr, f_bold = nullptr, f_title = nullptr, f_logo = nullptr, f_sub = nullptr;

    HANDLE proc = nullptr;
    bool running = false;

    // updater
    std::mutex mu;
    std::string latest_version;
    app::Release installer;
    bool update_found = false;
    bool installing = false;
    std::string upd_status;
    int progress = -1;           // 0..1000, -1 = none
    bool auto_check = true;
    bool checked_once = false;
    wstring footer = L"Ready";
} g;

// --------------------------------------------------------------------------- GDI helpers
HFONT make_font(int px, bool bold, const wchar_t* face = L"Segoe UI") {
    return CreateFontW(-px, 0, 0, 0, bold ? FW_SEMIBOLD : FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0,
                       CLEARTYPE_QUALITY, 0, face);
}

void text(HDC dc, int x, int y, int w, int h, const wstring& s, HFONT f, COLORREF col, UINT fmt) {
    HGDIOBJ o = SelectObject(dc, f);
    SetTextColor(dc, col);
    SetBkMode(dc, TRANSPARENT);
    RECT r{x, y, x + w, y + h};
    DrawTextW(dc, s.c_str(), -1, &r, fmt);
    SelectObject(dc, o);
}

void fill(HDC dc, RECT r, COLORREF c) {
    HBRUSH b = CreateSolidBrush(c);
    FillRect(dc, &r, b);
    DeleteObject(b);
}

void round_rect(HDC dc, RECT r, int rad, COLORREF fillc, COLORREF edgec, int edge_w = 1) {
    HBRUSH b = CreateSolidBrush(fillc);
    HPEN p = CreatePen(PS_SOLID, edge_w, edgec);
    HGDIOBJ ob = SelectObject(dc, b), op = SelectObject(dc, p);
    RoundRect(dc, r.left, r.top, r.right, r.bottom, rad, rad);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(b);
    DeleteObject(p);
}

void outline_rect(HDC dc, RECT r, COLORREF c, int w = 1) {
    HPEN p = CreatePen(PS_SOLID, w, c);
    HGDIOBJ op = SelectObject(dc, p), ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, r.left, r.top, r.right, r.bottom);
    SelectObject(dc, op);
    SelectObject(dc, ob);
    DeleteObject(p);
}

std::string kAppVersion_() { return app::kAppVersion; }
wstring ws(const std::string& s) { return win::widen(s); }
wstring ws(const char* s) { return win::widen(std::string(s)); }

// --------------------------------------------------------------------------- drawing
bool button(HDC dc, RECT r, const wstring& label, bool primary, bool enabled, int id, HFONT f = nullptr) {
    if (!f) f = g.f_bold;
    if (primary) {
        round_rect(dc, r, 10, enabled ? kAccent : RGB(30, 60, 68), enabled ? kAccent : kEdge);
        text(dc, r.left, r.top, r.right - r.left, r.bottom - r.top, label, f, RGB(6, 16, 22),
             DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    } else {
        round_rect(dc, r, 10, kPanel2, enabled ? kEdge : RGB(25, 30, 38));
        text(dc, r.left, r.top, r.right - r.left, r.bottom - r.top, label, f, enabled ? kText : kDim,
             DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
    if (id && enabled) g.hit[id] = r;
    return enabled;
}

void chip(HDC dc, int x, int y, const wstring& label, COLORREF col, int& out_w) {
    HGDIOBJ o = SelectObject(dc, g.f_small);
    SIZE sz;
    GetTextExtentPoint32W(dc, label.c_str(), (int)label.size(), &sz);
    SelectObject(dc, o);
    int w = sz.cx + 18, h = 24;
    round_rect(dc, RECT{x, y, x + w, y + h}, 12, RGB(16, 24, 30), col);
    text(dc, x, y, w, h, label, g.f_small, col, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    out_w = w;
}

void draw_sidebar(HDC dc, int H) {
    fill(dc, RECT{0, 0, kSidebar, H}, kSide);
    fill(dc, RECT{kSidebar - 1, 0, kSidebar, H}, kEdge);

    // logo
    text(dc, 24, 26, 200, 34, L"NURSULTAN", g.f_logo, kText, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    text(dc, 24, 60, 200, 22, L"C L I E N T", g.f_sub, kAccent, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    text(dc, 24, 88, 200, 18, ws(std::string("CONFIG: ") + app::kAppName + " " + app::kAppVersion), g.f_small, kDim,
         DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    const wchar_t* names[4] = {L"HOME", L"ENGINE", L"HOTKEYS", L"UPDATES"};
    const int ids[4] = {ID_TAB_HOME, ID_TAB_ENGINE, ID_TAB_HOTKEYS, ID_TAB_UPDATES};
    for (int i = 0; i < 4; ++i) {
        RECT r{14, 130 + i * 52, kSidebar - 14, 130 + i * 52 + 42};
        bool active = (int)g.page == i;
        if (active) round_rect(dc, r, 10, RGB(14, 30, 38), kAccent);
        HBRUSH b = CreateSolidBrush(active ? kAccent : RGB(40, 52, 66));
        HPEN p = CreatePen(PS_SOLID, 8, active ? kAccent : RGB(40, 52, 66));
        HGDIOBJ ob = SelectObject(dc, b), op = SelectObject(dc, p);
        HGDIOBJ pen0 = SelectObject(dc, p);
        RoundRect(dc, r.left + 14, r.top + 14, r.left + 22, r.top + 26, 4, 4);
        SelectObject(dc, pen0);
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(b);
        DeleteObject(p);
        text(dc, r.left + 34, r.top, 170, 42, names[i], active ? g.f_bold : g.f_norm, active ? kText : kDim,
             DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        g.hit[ids[i]] = r;
    }

    // bottom info
    text(dc, 22, H - 74, 200, 18, L"github.com/haloquit32-lgtm", g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
    text(dc, 22, H - 54, 200, 18, L"r1_ai_chess", g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
    text(dc, 22, H - 30, 200, 18, L"v" + ws(app::kAppVersion) + L"  //  C++", g.f_small, kAccent, DT_LEFT | DT_SINGLELINE);
}

void draw_header(HDC dc, int W, const wchar_t* title, const wchar_t* sub) {
    text(dc, kSidebar + 28, 24, 500, 36, title, g.f_title, kText, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    text(dc, kSidebar + 28, 60, 600, 22, sub, g.f_norm, kDim, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    int cw = 0;
    chip(dc, W - 130, 28, g.running ? L"RUNNING" : L"IDLE", g.running ? kGood : kDim, cw);
}

void section(HDC dc, int x, int y, int w, const wchar_t* t) {
    text(dc, x, y, w, 20, t, g.f_small, kDim, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    fill(dc, RECT{x, y + 22, x + w, y + 23}, kEdge);
}

void draw_home(HDC dc, int X, int W, int H) {
    int x = X + 28, w = W - X - 56;
    // big launch card
    round_rect(dc, RECT{x, 104, x + w, 330}, 16, kPanel, kEdge);
    text(dc, x + 24, 124, w - 48, 24, L"LIVE OVERLAY", g.f_bold, kAccent, DT_LEFT | DT_SINGLELINE);
    text(dc, x + 24, 152, w - 48, 44, L"Chess board recognition + Stockfish", g.f_norm, kText, DT_LEFT | DT_SINGLELINE);
    text(dc, x + 24, 180, w - 48, 44,
         L"Blue best-move arrows in the chess.com look, a 2x evaluation bar with the score\n"
         L"numbers (top when Black is winning, bottom when White is winning).",
         g.f_small, kDim, DT_LEFT | DT_WORDBREAK);

    RECT bl{x + 24, 246, x + 250, 306};
    button(dc, bl, g.running ? L"RESTART" : L"LAUNCH", true, true, ID_LAUNCH, g.f_title);
    RECT bs{x + 266, 246, x + 430, 306};
    button(dc, bs, L"STOP", false, g.running, ID_STOP);

    // switches
    round_rect(dc, RECT{x, 350, x + w, 350 + 2 * 62 + 20}, 16, kPanel, kEdge);
    text(dc, x + 24, 366, 300, 22, L"OVERLAY", g.f_bold, kAccent, DT_LEFT | DT_SINGLELINE);
    struct Row { const wchar_t* name; const wchar_t* desc; bool on; int id; };
    Row rows[2] = {
        {L"Best-move arrows", L"Drawn in blue, only the best lines", g.cfg.show_arrows, ID_TOGGLE_ARROWS},
        {L"Evaluation bar", L"Hidden while the site shows its own bar", g.cfg.show_bar, ID_TOGGLE_BAR},
    };
    for (int i = 0; i < 2; ++i) {
        int y = 398 + i * 62;
        text(dc, x + 24, y, 260, 24, rows[i].name, g.f_norm, kText, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        text(dc, x + 24, y + 24, 380, 20, rows[i].desc, g.f_small, kDim, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        RECT sw{x + w - 118, y + 4, x + w - 24, y + 34};
        round_rect(dc, sw, 15, rows[i].on ? kAccent2 : RGB(30, 36, 46), rows[i].on ? kAccent : kEdge);
        text(dc, sw.left, sw.top, sw.right - sw.left, sw.bottom - sw.top, rows[i].on ? L"ON" : L"OFF", g.f_bold,
             rows[i].on ? kText : kDim, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        g.hit[rows[i].id] = sw;
    }

    // board area
    round_rect(dc, RECT{x, 506, x + w, 590}, 16, kPanel, kEdge);
    text(dc, x + 24, 520, 400, 24, L"BOARD AREA", g.f_bold, kAccent, DT_LEFT | DT_SINGLELINE);
    wstring bbox = L"Auto-detect";
    if (g.cfg.bbox[2] > g.cfg.bbox[0] && g.cfg.bbox[3] > g.cfg.bbox[1])
        bbox = L"Manual: " + std::to_wstring(g.cfg.bbox[0]) + L"," + std::to_wstring(g.cfg.bbox[1]) + L" - " +
               std::to_wstring(g.cfg.bbox[2]) + L"," + std::to_wstring(g.cfg.bbox[3]);
    text(dc, x + 24, 548, 500, 24, bbox, g.f_norm, kText, DT_LEFT | DT_SINGLELINE);
    RECT sb{x + w - 260, 526, x + w - 24, 570};
    button(dc, sb, L"SELECT ON SCREEN", false, true, ID_SELECT_BOARD);
    text(dc, x + 24, 600, w - 48, 20, g.running ? L"Tip: the board selector also works from the overlay hotkey." : L"Press LAUNCH to start the overlay.",
         g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
}

struct Field {
    int id;
    const wchar_t* label;
    std::string value;
    bool numeric;
};

void draw_rows(HDC dc, int X, int W, const std::vector<Field>& fields, int y0, int row_h, bool with_browse) {
    int x = X + 28, w = W - X - 56;
    for (size_t i = 0; i < fields.size(); ++i) {
        int y = y0 + (int)i * row_h;
        round_rect(dc, RECT{x, y, x + w, y + row_h - 8}, 10, kPanel, kEdge);
        text(dc, x + 18, y, 260, row_h - 8, fields[i].label, g.f_norm, kText, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        RECT vr{x + 300, y + 6, x + w - (with_browse && i == 0 ? 130 : 18), y + row_h - 14};
        round_rect(dc, vr, 8, kPanel2, RGB(45, 58, 74));
        bool editing = g.edit && g.edit_id == fields[i].id;
        text(dc, vr.left + 10, vr.top, vr.right - vr.left - 16, vr.bottom - vr.top, editing ? L"" : ws(fields[i].value),
             fields[i].numeric ? g.f_norm : g.f_small, editing ? kAccent : kText,
             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        g.hit[fields[i].id] = vr;
        if (with_browse && i == 0) {
            RECT br{vr.right + 8, y + 6, x + w - 18, y + row_h - 14};
            button(dc, br, L"BROWSE", false, true, ID_ENG_BROWSE, g.f_norm);
        }
    }
}

std::vector<Field> engine_fields() {
    return {
        {ID_ENG_PATH, L"Stockfish path", g.cfg.engine.path, false},
        {ID_ENG_THREADS, L"Threads", std::to_string(g.cfg.engine.threads), true},
        {ID_ENG_HASH, L"Hash (MB)", std::to_string(g.cfg.engine.hash_mb), true},
        {ID_ENG_MULTIPV, L"MultiPV lines", std::to_string(g.cfg.engine.multipv), true},
        {ID_ENG_DEPTH, L"Depth limit (0 = auto)", std::to_string(g.cfg.engine.depth), true},
        {ID_ENG_MOVETIME, L"Move time (ms)", std::to_string(g.cfg.engine.movetime_ms), true},
        {ID_ENG_SKILL, L"Skill level (0-20)", std::to_string(g.cfg.engine.skill), true},
    };
}

std::vector<Field> hotkey_fields() {
    return {
        {ID_HK_OVERLAY, L"Toggle overlay", g.cfg.hotkeys.toggle_overlay, false},
        {ID_HK_ARROWS, L"Toggle best-move arrows", g.cfg.hotkeys.toggle_arrows, false},
        {ID_HK_BAR, L"Toggle evaluation bar", g.cfg.hotkeys.toggle_bar, false},
        {ID_HK_SELECT, L"Select board area", g.cfg.hotkeys.select_board, false},
        {ID_HK_REANALYZE, L"Re-analyze now", g.cfg.hotkeys.reanalyze, false},
        {ID_HK_QUIT, L"Quit overlay", g.cfg.hotkeys.quit_app, false},
    };
}

void draw_engine(HDC dc, int X, int W) {
    int x = X + 28, w = W - X - 56;
    text(dc, x, 92, w, 20, L"These are the binds passed to Stockfish as UCI options (Threads, Hash, MultiPV, Skill Level). Click a value to edit.",
         g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
    draw_rows(dc, X, W, engine_fields(), 122, 58, true);
    text(dc, x, 122 + 7 * 58 + 6, w, 22,
         L"Changes are saved automatically to %APPDATA%\\ChessVLM\\chessvlm.ini and applied on the next launch.",
         g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
}

void draw_hotkeys(HDC dc, int X, int W) {
    int x = X + 28, w = W - X - 56;
    text(dc, x, 92, w, 20, L"Global hotkeys. Click a value and type a key such as F8 or Ctrl+F8.", g.f_small, kDim,
         DT_LEFT | DT_SINGLELINE);
    draw_rows(dc, X, W, hotkey_fields(), 122, 58, false);
}

void draw_updates(HDC dc, int X, int W) {
    int x = X + 28, w = W - X - 56;
    round_rect(dc, RECT{x, 104, x + w, 200}, 16, kPanel, kEdge);
    text(dc, x + 24, 120, w - 48, 22, L"INSTALLED VERSION", g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
    text(dc, x + 24, 142, w - 48, 40, L"ChessVLM " + ws(app::kAppVersion), g.f_title, kText, DT_LEFT | DT_SINGLELINE);
    text(dc, x + 420, 142, w - 444, 40, L"NURSULTAN CLIENT", g.f_norm, kAccent, DT_LEFT | DT_SINGLELINE);

    round_rect(dc, RECT{x, 218, x + w, 300}, 16, kPanel, kEdge);
    text(dc, x + 24, 232, w - 48, 20, L"UPDATE STATUS", g.f_small, kDim, DT_LEFT | DT_SINGLELINE);
    wstring st = g.upd_status.empty() ? L"Not checked yet" : ws(g.upd_status);
    COLORREF stc = g.update_found ? kGood : kText;
    if (g.upd_status.find("failed") != std::string::npos || g.upd_status.find("error") != std::string::npos) stc = kBad;
    text(dc, x + 24, 256, w - 48, 30, st, g.f_norm, stc, DT_LEFT | DT_SINGLELINE);

    if (g.progress >= 0) {
        RECT bar{x + 24, 320, x + w - 24, 336};
        round_rect(dc, bar, 8, kPanel2, kEdge);
        int fillw = (int)((bar.right - bar.left - 4) * (g.progress > 1000 ? 1000 : g.progress) / 1000);
        if (fillw > 0) round_rect(dc, RECT{bar.left + 2, bar.top + 2, bar.left + 2 + fillw, bar.bottom - 2}, 6, kAccent, kAccent);
    }

    RECT bc{x + 24, 358, x + 280, 408};
    button(dc, bc, L"CHECK FOR UPDATES", false, !g.installing, ID_CHECK);
    RECT bi{x + 296, 358, x + 552, 408};
    button(dc, bi, L"INSTALL UPDATE", true, g.update_found && !g.installing, ID_INSTALL);

    // auto-check tick box
    RECT cb{x + 24, 436, x + 44, 456};
    round_rect(dc, cb, 5, g.auto_check ? kAccent : kPanel2, g.auto_check ? kAccent : kEdge);
    if (g.auto_check) text(dc, cb.left, cb.top - 1, 20, 20, L"x", g.f_bold, RGB(6, 16, 22), DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    g.hit[ID_AUTOCHECK] = RECT{x + 24, 432, x + 330, 464};
    text(dc, x + 56, 436, 320, 22, L"Check for updates when the launcher starts", g.f_norm, kText, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    text(dc, x + 24, 496, w - 48, 60,
         L"The launcher downloads the official installer from the GitHub release, verifies its SHA-256\n"
         L"and runs it silently. Your settings in %APPDATA%\\ChessVLM stay untouched.",
         g.f_small, kDim, DT_LEFT | DT_WORDBREAK);
}

void paint(HDC dc, int W, int H) {
    g.hit.clear();
    fill(dc, RECT{0, 0, W, H}, kBg);
    draw_sidebar(dc, H);

    HBRUSH ob = (HBRUSH)SelectObject(dc, GetStockObject(WHITE_BRUSH));
    (void)ob;

    switch (g.page) {
        case P_HOME:
            draw_header(dc, W, L"HOME", L"Launch the overlay and switch what it draws");
            draw_home(dc, kSidebar, W, H);
            break;
        case P_ENGINE:
            draw_header(dc, W, L"ENGINE", L"Engine binds: UCI options of Stockfish");
            draw_engine(dc, kSidebar, W);
            break;
        case P_HOTKEYS:
            draw_header(dc, W, L"HOTKEYS", L"Global hotkeys of the overlay");
            draw_hotkeys(dc, kSidebar, W);
            break;
        case P_UPDATES:
            draw_header(dc, W, L"UPDATES", L"Auto-update from the GitHub release");
            draw_updates(dc, kSidebar, W);
            break;
    }

    // footer
    fill(dc, RECT{kSidebar, H - 34, W, H}, kSide);
    fill(dc, RECT{kSidebar, H - 34, W, H - 33}, kEdge);
    text(dc, kSidebar + 28, H - 34, W - kSidebar - 56, 34, g.footer, g.f_small, kDim, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
}

void repaint() { InvalidateRect(g.hwnd, nullptr, FALSE); }

// --------------------------------------------------------------------------- editing
void commit_edit() {
    if (!g.edit) return;
    wchar_t buf[1024];
    GetWindowTextW(g.edit, buf, 1024);
    std::string v = win::narrow(buf);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\r')) v.pop_back();
    int id = g.edit_id;
    auto num = [&](int lo, int hi, int def) {
        int n = std::atoi(v.c_str());
        if (n < lo) n = lo;
        if (n > hi) n = hi;
        return v.empty() ? def : n;
    };
    switch (id) {
        case ID_ENG_PATH: g.cfg.engine.path = v; break;
        case ID_ENG_THREADS: g.cfg.engine.threads = num(1, 64, g.cfg.engine.threads); break;
        case ID_ENG_HASH: g.cfg.engine.hash_mb = num(16, 16384, g.cfg.engine.hash_mb); break;
        case ID_ENG_MULTIPV: g.cfg.engine.multipv = num(1, 5, g.cfg.engine.multipv); break;
        case ID_ENG_DEPTH: g.cfg.engine.depth = num(0, 60, g.cfg.engine.depth); break;
        case ID_ENG_MOVETIME: g.cfg.engine.movetime_ms = num(50, 60000, g.cfg.engine.movetime_ms); break;
        case ID_ENG_SKILL: g.cfg.engine.skill = num(0, 20, g.cfg.engine.skill); break;
        case ID_HK_OVERLAY: g.cfg.hotkeys.toggle_overlay = v; break;
        case ID_HK_ARROWS: g.cfg.hotkeys.toggle_arrows = v; break;
        case ID_HK_BAR: g.cfg.hotkeys.toggle_bar = v; break;
        case ID_HK_SELECT: g.cfg.hotkeys.select_board = v; break;
        case ID_HK_REANALYZE: g.cfg.hotkeys.reanalyze = v; break;
        case ID_HK_QUIT: g.cfg.hotkeys.quit_app = v; break;
    }
    int vk = 0, mods = 0;
    if (id >= 400 && id < 500 && !v.empty() && !cfg::parse_hotkey(v, vk, mods)) {
        g.footer = L"Hotkey not recognized: " + ws(v) + L" (examples: F8, Ctrl+F8, Shift+Q)";
    } else {
        cfg::save(win::config_path(), g.cfg);
        g.footer = L"Saved: " + ws(win::config_path());
    }
    DestroyWindow(g.edit);
    g.edit = nullptr;
    g.edit_id = 0;
}

LRESULT CALLBACK edit_sub(HWND h, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR, DWORD_PTR) {
    if (msg == WM_KEYDOWN) {
        if (wp == VK_RETURN) {
            SetFocus(GetParent(h));
            return 0;
        }
        if (wp == VK_ESCAPE) {
            g.edit_id = 0;                 // cancel: ignore the text
            wchar_t cur[4] = L"";
            (void)cur;
            SetFocus(GetParent(h));
            return 0;
        }
    }
    return DefSubclassProc(h, msg, wp, lp);
}

void begin_edit(int id, RECT r, const std::string& value) {
    commit_edit();
    g.edit_id = id;
    g.edit = CreateWindowExW(0, L"EDIT", ws(value).c_str(), WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL, r.left + 6, r.top + 2,
                             r.right - r.left - 12, r.bottom - r.top - 4, g.hwnd, (HMENU)(INT_PTR)9000, nullptr, nullptr);
    SendMessageW(g.edit, WM_SETFONT, (WPARAM)g.f_norm, TRUE);
    SendMessageW(g.edit, EM_SETSEL, 0, -1);
    SetWindowSubclass(g.edit, edit_sub, 1, 0);
    SetFocus(g.edit);
}

// --------------------------------------------------------------------------- actions
void start_overlay() {
    if (g.running) return;
    std::string exe = win::exe_dir() + "\\chessvlm.exe";
    if (!win::file_exists(exe)) {
        g.footer = L"chessvlm.exe not found next to the launcher";
        repaint();
        return;
    }
    cfg::save(win::config_path(), g.cfg);            // the overlay reads the edited binds
    std::wstring cmd = L"\"" + win::widen(exe) + L"\" --overlay";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring cwd = win::widen(win::exe_dir());
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE, nullptr, cwd.c_str(), &si, &pi)) {
        if (g.proc) CloseHandle(g.proc);
        g.proc = pi.hProcess;
        CloseHandle(pi.hThread);
        g.running = true;
        g.footer = L"Overlay started";
    } else {
        g.footer = L"Cannot start chessvlm.exe (" + std::to_wstring(GetLastError()) + L")";
    }
    repaint();
}

void stop_overlay() {
    if (g.proc) {
        TerminateProcess(g.proc, 0);
        CloseHandle(g.proc);
        g.proc = nullptr;
    }
    g.running = false;
    g.footer = L"Overlay stopped";
    repaint();
}

void start_update_check() {
    if (g.installing) return;
    g.upd_status = "Checking GitHub for the latest release...";
    g.update_found = false;
    g.progress = -1;
    repaint();
    std::thread([] {
        std::string body, err, ver;
        std::string url = std::string("https://api.github.com/repos/") + app::kRepo + "/releases/latest";
        bool ok = http::get_string(url, body, &err) && app::parse_release_tag(body, ver);
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(g.mu);
                g.upd_status = "Update check failed: " + (err.empty() ? std::string("no release info") : err);
                g.update_found = false;
            }
            PostMessageW(g.hwnd, WM_UPD, 2, 0);
            return;
        }
        bool newer = app::is_newer(ver, app::kAppVersion);
        app::Release inst;
        bool have_inst = newer && app::parse_installer_asset(body, ver, inst);
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.latest_version = ver;
            g.update_found = newer && have_inst;
            if (!newer) g.upd_status = "You have the latest version (v" + std::string(app::kAppVersion) + ")";
            else if (!have_inst) g.upd_status = "v" + ver + " is out, but the release has no installer asset";
            else g.upd_status = "Update available: v" + ver + " (installed v" + kAppVersion_() + ")";
            if (g.update_found) g.installer = inst;
        }
        PostMessageW(g.hwnd, WM_UPD, g.update_found ? 1 : 0, 0);
    }).detach();
}

void install_update() {
    app::Release rel;
    {
        std::lock_guard<std::mutex> lk(g.mu);
        if (!g.update_found) return;
        rel = g.installer;
    }
    g.installing = true;
    g.progress = 0;
    g.upd_status = "Downloading " + rel.asset_name + "...";
    repaint();
    std::thread([rel] {
        std::string dest = win::temp_dir() + "ChessVLM-setup-" + rel.version + ".exe";
        std::string err;
        long long last_post = 0;
        bool ok = http::download_file(rel.asset_url, dest,
                                      [&](long long done, long long total) {
                                          long long now = GetTickCount64();
                                          if (now - last_post < 200) return;
                                          last_post = now;
                                          int permille = total > 0 ? (int)(done * 1000 / total) : 0;
                                          PostMessageW(g.hwnd, WM_PROG, (WPARAM)permille, 0);
                                      },
                                      &err);
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(g.mu);
                g.installing = false;
                g.progress = -1;
                g.upd_status = "Download failed: " + err;
            }
            PostMessageW(g.hwnd, WM_INSTALL_DONE, 0, 0);
            return;
        }
        std::string want = rel.sha256;
        if (want.rfind("need:", 0) == 0) {
            std::string body;
            if (http::get_string(want.substr(5), body)) {
                size_t i = 0;
                want.clear();
                while (i < body.size() && want.size() < 64 && std::isxdigit((unsigned char)body[i])) want += (char)std::tolower((unsigned char)body[i++]);
            } else {
                want.clear();
            }
        }
        bool verified = false;
        if (!want.empty()) {
            std::string got;
            verified = app::sha256_file(dest, got) && got == want;
            if (!verified) {
                {
                    std::lock_guard<std::mutex> lk(g.mu);
                    g.installing = false;
                    g.progress = -1;
                    g.upd_status = "SHA-256 mismatch, installer deleted";
                }
                DeleteFileW(win::widen(dest).c_str());
                PostMessageW(g.hwnd, WM_INSTALL_DONE, 0, 0);
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.upd_status = "Running the installer (silent)...";
        }
        PostMessageW(g.hwnd, WM_PROG, (WPARAM)-1, 0);
        std::wstring cmd = L"\"" + win::widen(dest) + L"\" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART";
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        bool started = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi) != 0;
        DWORD code = 1;
        if (started) {
            WaitForSingleObject(pi.hProcess, 10 * 60 * 1000);
            GetExitCodeProcess(pi.hProcess, &code);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
        }
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.installing = false;
            g.progress = -1;
            g.update_found = false;
            g.upd_status = started && code == 0
                               ? "Installed v" + rel.version + ". Restart the launcher to use it."
                               : "Installer failed (code " + std::to_string(code) + ")";
        }
        PostMessageW(g.hwnd, WM_INSTALL_DONE, started && code == 0 ? 1 : 0, 0);
    }).detach();
}

void pick_stockfish() {
    wchar_t buf[MAX_PATH] = L"";
    OPENFILENAMEW of{};
    of.lStructSize = sizeof(of);
    of.hwndOwner = g.hwnd;
    of.lpstrFilter = L"Stockfish executable (*.exe)\0*.exe\0All files\0*.*\0";
    of.lpstrFile = buf;
    of.nMaxFile = MAX_PATH;
    of.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    of.lpstrTitle = L"Choose the Stockfish executable";
    if (GetOpenFileNameW(&of)) {
        g.cfg.engine.path = win::narrow(buf);
        cfg::save(win::config_path(), g.cfg);
        g.footer = L"Saved Stockfish path";
        repaint();
    }
}

// --------------------------------------------------------------------------- window
void click(int id) {
    switch (id) {
        case ID_TAB_HOME: g.page = P_HOME; break;
        case ID_TAB_ENGINE: g.page = P_ENGINE; break;
        case ID_TAB_HOTKEYS: g.page = P_HOTKEYS; break;
        case ID_TAB_UPDATES: g.page = P_UPDATES; break;
        case ID_LAUNCH: start_overlay(); break;
        case ID_STOP: stop_overlay(); break;
        case ID_TOGGLE_ARROWS:
            g.cfg.show_arrows = !g.cfg.show_arrows;
            cfg::save(win::config_path(), g.cfg);
            g.footer = L"Saved: best-move arrows " + wstring(g.cfg.show_arrows ? L"on" : L"off") + L" (applied on next launch)";
            break;
        case ID_TOGGLE_BAR:
            g.cfg.show_bar = !g.cfg.show_bar;
            cfg::save(win::config_path(), g.cfg);
            g.footer = L"Saved: evaluation bar " + wstring(g.cfg.show_bar ? L"on" : L"off") + L" (applied on next launch)";
            break;
        case ID_CHECK: start_update_check(); return;
        case ID_INSTALL: install_update(); return;
        case ID_AUTOCHECK: g.auto_check = !g.auto_check; break;
        case ID_ENG_BROWSE: pick_stockfish(); return;
        case ID_SELECT_BOARD: {
            start_overlay();
            g.footer = L"Pick the board with the overlay's board hotkey (default F8) on the game window";
            break;
        }
    }
    repaint();
}

LRESULT CALLBACK wnd_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC dc = BeginPaint(h, &ps);
            RECT cr;
            GetClientRect(h, &cr);
            HDC mem = CreateCompatibleDC(dc);
            HBITMAP bmp = CreateCompatibleBitmap(dc, cr.right, cr.bottom);
            HGDIOBJ old = SelectObject(mem, bmp);
            paint(mem, cr.right, cr.bottom);
            BitBlt(dc, 0, 0, cr.right, cr.bottom, mem, 0, 0, SRCCOPY);
            SelectObject(mem, old);
            DeleteObject(bmp);
            DeleteDC(mem);
            EndPaint(h, &ps);
            return 0;
        }
        case WM_CTLCOLOREDIT: {
            HDC dc = (HDC)wp;
            SetTextColor(dc, kAccent);
            SetBkColor(dc, kPanel2);
            if (!g.edit_brush) g.edit_brush = CreateSolidBrush(kPanel2);
            return (LRESULT)g.edit_brush;
        }
        case WM_LBUTTONDOWN: {
            POINT p{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            if (g.edit) {
                RECT er;
                GetWindowRect(g.edit, &er);
                POINT sp{p.x, p.y};
                ClientToScreen(h, &sp);
                if (!PtInRect(&er, sp)) commit_edit();
            }
            for (const auto& kv : g.hit)
                if (PtInRect(&kv.second, p)) { click(kv.first); break; }
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wp), code = HIWORD(wp);
            if (id == 9000 && code == EN_KILLFOCUS) { commit_edit(); repaint(); }
            return 0;
        }
        case WM_TIMER: {
            if (g.running && g.proc && WaitForSingleObject(g.proc, 0) == WAIT_OBJECT_0) {
                CloseHandle(g.proc);
                g.proc = nullptr;
                g.running = false;
                g.footer = L"Overlay exited";
                repaint();
            }
            return 0;
        }
        case WM_UPD:
            repaint();
            return 0;
        case WM_PROG: {
            int p = (int)wp;
            if (p < 0) { g.installing = false; g.progress = -1; }
            else g.progress = p;
            repaint();
            return 0;
        }
        case WM_INSTALL_DONE:
            g.installing = false;
            g.progress = -1;
            repaint();
            return 0;
        case WM_DESTROY:
            if (g.proc) TerminateProcess(g.proc, 0);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

}  // namespace

int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int) {
    g.cfg = cfg::load(win::config_path());
    if (g.cfg.engine.path.empty()) {
        std::string sf = win::find_stockfish();
        if (!sf.empty()) g.cfg.engine.path = sf;
    }
    g.f_logo = make_font(26, true);
    g.f_sub = make_font(12, true);
    g.f_title = make_font(22, true);
    g.f_bold = make_font(15, true);
    g.f_norm = make_font(15, false);
    g.f_small = make_font(13, false);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = nullptr;
    wc.lpszClassName = L"NursultanLauncher";
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    RegisterClassExW(&wc);

    RECT wr{0, 0, 1010, 690};
    AdjustWindowRectEx(&wr, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, FALSE, 0);
    HWND h = CreateWindowExW(0, wc.lpszClassName, L"NURSULTAN CLIENT - ChessVLM Launcher",
                             WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, CW_USEDEFAULT, CW_USEDEFAULT,
                             wr.right - wr.left, wr.bottom - wr.top, nullptr, nullptr, inst, nullptr);
    if (!h) return 1;
    g.hwnd = h;
    ShowWindow(h, SW_SHOW);
    UpdateWindow(h);
    SetTimer(h, 1, 400, nullptr);

    if (g.cfg.engine.path.empty()) g.footer = L"Stockfish path is not set - open ENGINE and pick stockfish.exe";

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return 0;
}
