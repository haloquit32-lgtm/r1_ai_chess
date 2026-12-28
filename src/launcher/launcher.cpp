// launcher.cpp — r1chess AI launcher: Win32 + GDI+, dark blue custom-drawn UI.
// Pages: HOME (artwork + version + LAUNCH/STOP + spinner), SETTINGS (switches: arrows,
// eval bar, game check — no engine binds), HOTKEYS, UPDATES (GitHub release, SHA-256,
// silent install). Custom title bar: drag to move, minimize, close, exit icon bottom-left.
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
#include <objidl.h>
#include <gdiplus.h>

#include <atomic>
#include <cctype>
#include <cmath>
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
using Gdiplus::Color;
using Gdiplus::Graphics;
using Gdiplus::GraphicsPath;
using Gdiplus::RectF;
using Gdiplus::SolidBrush;
using Gdiplus::Pen;
using Gdiplus::PointF;

// ---------------------------------------------------------------- palette (dark blue)
constexpr int kWinW = 940, kWinH = 620;
constexpr int kTitleH = 44;
constexpr int kSideW = 72;
const COLORREF kBg = RGB(10, 14, 24);
const COLORREF kSide = RGB(8, 11, 20);
const COLORREF kPanel = RGB(17, 23, 39);
const COLORREF kPanel2 = RGB(24, 32, 53);
const COLORREF kEdge = RGB(35, 46, 72);
const COLORREF kAccent = RGB(92, 143, 255);
const COLORREF kAccentSoft = RGB(40, 62, 112);
const COLORREF kText = RGB(231, 237, 250);
const COLORREF kDim = RGB(120, 136, 164);
const COLORREF kGood = RGB(74, 222, 128);
const COLORREF kBad = RGB(248, 113, 113);

enum Page { P_HOME = 0, P_TOGGLES = 1, P_HOTKEYS = 2, P_UPDATES = 3 };
enum Id {
    ID_NONE = 0,
    ID_TAB_HOME = 100, ID_TAB_TOGGLES, ID_TAB_HOTKEYS, ID_TAB_UPDATES,
    ID_MIN = 120, ID_CLOSE, ID_EXIT,
    ID_LAUNCH = 200, ID_STOP,
    ID_TOGGLE_ARROWS = 210, ID_TOGGLE_BAR, ID_TOGGLE_GAME,
    ID_HK_OVERLAY = 400, ID_HK_ARROWS, ID_HK_BAR, ID_HK_SELECT, ID_HK_REANALYZE, ID_HK_QUIT,
    ID_CHECK = 500, ID_INSTALL, ID_AUTOCHECK,
};
const UINT WM_UPD = WM_APP + 1;
const UINT WM_PROG = WM_APP + 2;
const UINT WM_INSTALL_DONE = WM_APP + 3;

struct State {
    HWND hwnd = nullptr;
    HWND edit = nullptr;
    int edit_id = 0;
    HBRUSH edit_brush = nullptr;
    Page page = P_HOME;
    cfg::Settings cfg;
    std::map<int, RECT> hit;
    int hover = 0;

    HFONT f_edit = nullptr;

    HANDLE proc = nullptr;
    bool running = false;
    float spin = 0.0f;
    wstring status_line = L"Ready";
    wstring footer_msg;           // transient message at the bottom ("" -> repo url)

    // updater
    std::mutex mu;
    std::string latest_version;
    app::Release installer;
    bool update_found = false;
    bool installing = false;
    std::string upd_status;
    int progress = -1;            // 0..1000, -1 = none
    bool auto_check = true;
    bool checked_once = false;
} S;

std::string kAppVersion_();

Color col(COLORREF c, BYTE a = 255) { return Color(a, GetRValue(c), GetGValue(c), GetBValue(c)); }
wstring ws(const std::string& s) { return win::widen(s); }

// ---------------------------------------------------------------- GDI+ helpers
void add_round(GraphicsPath& p, float x, float y, float w, float h, float r) {
    if (r > w * 0.5f) r = w * 0.5f;
    if (r > h * 0.5f) r = h * 0.5f;
    float d = r * 2.0f;
    p.AddArc(x, y, d, d, 180, 90);
    p.AddArc(x + w - d, y, d, d, 270, 90);
    p.AddArc(x + w - d, y + h - d, d, d, 0, 90);
    p.AddArc(x, y + h - d, d, d, 90, 90);
    p.CloseFigure();
}

void round_fill(Graphics& g, float x, float y, float w, float h, float r, Color fill, Color edge = Color(0, 0, 0, 0),
                float ew = 1.0f) {
    GraphicsPath p;
    add_round(p, x, y, w, h, r);
    if (fill.GetA() > 0) {
        SolidBrush b(fill);
        g.FillPath(&b, &p);
    }
    if (edge.GetA() > 0) {
        Pen pen(edge, ew);
        g.DrawPath(&pen, &p);
    }
}

void round_line(Graphics& g, float x0, float y0, float x1, float y1, Color c, float w = 2.0f) {
    Pen pen(c, w);
    pen.SetStartCap(Gdiplus::LineCapRound);
    pen.SetEndCap(Gdiplus::LineCapRound);
    g.DrawLine(&pen, x0, y0, x1, y1);
}

// Text: GDI+ DrawString adds ~1/6 em padding, compensate so the layout stays exact.
void tx(Graphics& g, float x, float y, float w, float h, const wstring& s, float px, bool bold, Color c,
        int align = 0 /*0 left, 1 center, 2 right*/, int valign = 1 /*0 top, 1 middle*/, bool wrap = false,
        bool ellipsis = false) {
    Gdiplus::FontFamily fam(L"Segoe UI");
    Gdiplus::Font font(&fam, px, bold ? Gdiplus::FontStyleBold : Gdiplus::FontStyleRegular, Gdiplus::UnitPixel);
    Gdiplus::StringFormat fmt;
    fmt.SetAlignment(align == 1 ? Gdiplus::StringAlignmentCenter
                                : (align == 2 ? Gdiplus::StringAlignmentFar : Gdiplus::StringAlignmentNear));
    fmt.SetLineAlignment(valign == 1 ? Gdiplus::StringAlignmentCenter : Gdiplus::StringAlignmentNear);
    fmt.SetFormatFlags(wrap ? Gdiplus::StringFormatFlagsLineLimit : Gdiplus::StringFormatFlagsNoWrap);
    if (ellipsis) fmt.SetTrimming(Gdiplus::StringTrimmingEllipsisCharacter);
    float padx = px * 0.1667f, pady = px * 0.10f;
    RectF rc(x - padx, y - pady, w + padx * 2, h + pady * 2);
    SolidBrush br(c);
    g.DrawString(s.c_str(), (INT)s.size(), &font, rc, &fmt, &br);
}

// ---------------------------------------------------------------- shared widgets
void button(Graphics& g, RECT r, const wstring& label, int kind /*0 ghost, 1 primary, 2 danger*/, int id,
            bool enabled = true) {
    bool hov = enabled && S.hover == id;
    Color fill = col(kPanel2), edge = col(kEdge), txt = col(kText);
    if (kind == 1) {
        fill = col(hov ? RGB(120, 165, 255) : kAccent);
        edge = fill;
        txt = col(RGB(8, 14, 26));
        if (!enabled) { fill = col(RGB(30, 44, 72)); edge = col(kEdge); txt = col(kDim); }
    } else if (kind == 2) {
        fill = col(hov ? RGB(70, 28, 36) : RGB(45, 22, 30));
        edge = col(kBad);
        txt = col(kBad);
        if (!enabled) { fill = col(kPanel2); edge = col(kEdge); txt = col(kDim); }
    } else {
        if (hov) { fill = col(RGB(32, 42, 68)); edge = col(kAccentSoft); }
        if (!enabled) { fill = col(kPanel2); edge = col(kEdge); txt = col(kDim); }
    }
    round_fill(g, (float)r.left, (float)r.top, (float)(r.right - r.left), (float)(r.bottom - r.top), 10.0f, fill, edge);
    tx(g, (float)r.left, (float)r.top, (float)(r.right - r.left), (float)(r.bottom - r.top), label, 14.0f, true, txt,
       1, 1);
    if (enabled && id) S.hit[id] = r;
}

void switch_ctl(Graphics& g, float x, float y, bool on, int id) {
    const float w = 50.0f, h = 26.0f;
    round_fill(g, x, y, w, h, h * 0.5f, on ? col(kAccent) : col(kPanel2), on ? col(kAccent) : col(kEdge));
    float kx = on ? x + w - 13.0f : x + 13.0f;
    SolidBrush knob(on ? col(RGB(245, 248, 255)) : col(RGB(120, 136, 164)));
    g.FillEllipse(&knob, kx - 9.0f, y + h * 0.5f - 9.0f, 18.0f, 18.0f);
    (void)id;
}

void spinner(Graphics& g, float cx, float cy, float r, bool active) {
    if (!active) {
        Pen pen(col(RGB(46, 58, 86)), 2.2f);
        g.DrawEllipse(&pen, cx - r, cy - r, r * 2.0f, r * 2.0f);
        return;
    }
    Pen pen(col(kAccent), 2.4f);
    pen.SetStartCap(Gdiplus::LineCapRound);
    pen.SetEndCap(Gdiplus::LineCapRound);
    g.DrawArc(&pen, cx - r, cy - r, r * 2.0f, r * 2.0f, S.spin, 250.0f);
}

// ---------------------------------------------------------------- icons (sidebar)
void icon_home(Graphics& g, float cx, float cy, Color c) {
    Pen pen(c, 2.0f);
    pen.SetLineJoin(Gdiplus::LineJoinRound);
    PointF roof[3] = {{cx - 12, cy - 1}, {cx, cy - 12}, {cx + 12, cy - 1}};
    g.DrawLines(&pen, roof, 3);
    PointF body[5] = {{cx - 8, cy + 1}, {cx - 8, cy + 11}, {cx + 8, cy + 11}, {cx + 8, cy + 1}};
    g.DrawLines(&pen, body, 4);
}
void icon_sliders(Graphics& g, float cx, float cy, Color c) {
    Pen pen(c, 2.0f);
    pen.SetStartCap(Gdiplus::LineCapRound);
    pen.SetEndCap(Gdiplus::LineCapRound);
    const float ys[3] = {cy - 9, cy, cy + 9};
    const float kx[3] = {cx + 4, cx - 5, cx + 1};
    for (int i = 0; i < 3; ++i) {
        g.DrawLine(&pen, cx - 12, ys[i], cx + 12, ys[i]);
        SolidBrush fill(col(kSide));
        g.FillEllipse(&fill, kx[i] - 4.5f, ys[i] - 4.5f, 9.0f, 9.0f);
        Pen p2(c, 2.0f);
        g.DrawEllipse(&p2, kx[i] - 4.5f, ys[i] - 4.5f, 9.0f, 9.0f);
    }
}
void icon_keys(Graphics& g, float cx, float cy, Color c) {
    Pen pen(c, 2.0f);
    pen.SetLineJoin(Gdiplus::LineJoinRound);
    g.DrawRectangle(&pen, (Gdiplus::REAL)(cx - 12), (Gdiplus::REAL)(cy - 8), (Gdiplus::REAL)24, (Gdiplus::REAL)16);
    g.DrawLine(&pen, cx - 7, cy + 3, cx + 7, cy + 3);
    for (int i = 0; i < 3; ++i) g.DrawLine(&pen, cx - 7 + i * 6, cy - 3, cx - 4 + i * 6, cy - 3);
}
void icon_update(Graphics& g, float cx, float cy, Color c) {
    Pen pen(c, 2.0f);
    pen.SetStartCap(Gdiplus::LineCapRound);
    pen.SetEndCap(Gdiplus::LineCapRound);
    g.DrawLine(&pen, cx, cy - 11, cx, cy + 2);
    PointF ch[3] = {{cx - 5, cy - 3}, {cx, cy + 3}, {cx + 5, cy - 3}};
    g.DrawLines(&pen, ch, 3);
    g.DrawLine(&pen, cx - 11, cy + 7, cx + 11, cy + 7);
    g.DrawLine(&pen, cx - 11, cy + 7, cx - 11, cy + 10);
    g.DrawLine(&pen, cx + 11, cy + 7, cx + 11, cy + 10);
    g.DrawLine(&pen, cx - 11, cy + 10, cx + 11, cy + 10);
}
void icon_exit(Graphics& g, float cx, float cy, Color c) {
    Pen pen(c, 2.0f);
    pen.SetLineJoin(Gdiplus::LineJoinRound);
    pen.SetStartCap(Gdiplus::LineCapRound);
    pen.SetEndCap(Gdiplus::LineCapRound);
    PointF door[4] = {{cx - 2, cy - 11}, {cx - 11, cy - 11}, {cx - 11, cy + 11}, {cx - 2, cy + 11}};
    g.DrawLines(&pen, door, 4);
    g.DrawLine(&pen, cx - 2, cy, cx + 11, cy);
    PointF ch[3] = {{cx + 5, cy - 5}, {cx + 11, cy}, {cx + 5, cy + 5}};
    g.DrawLines(&pen, ch, 3);
}

// ---------------------------------------------------------------- artwork (hero card)
void draw_art(Graphics& g, float x, float y, float w, float h) {
    GraphicsPath clip;
    add_round(clip, x, y, w, h, 16.0f);
    g.SetClip(&clip);

    Gdiplus::LinearGradientBrush bg(PointF(x, y), PointF(x, y + h), Color(255, 126, 24, 58), Color(255, 16, 10, 24));
    g.FillRectangle(&bg, x, y, w, h);
    // lower haze bands
    for (int i = 0; i < 5; ++i) {
        float by = y + h * 0.48f + i * h * 0.07f;
        SolidBrush band(Color(26, 255, 120, 110));
        g.FillEllipse(&band, x - w * 0.2f, by, w * 1.4f, h * 0.06f);
    }
    // stars
    struct Star { float u, v, r; };
    static const Star stars[] = {{0.16f, 0.10f, 1.4f}, {0.32f, 0.06f, 1.0f}, {0.70f, 0.08f, 1.3f}, {0.86f, 0.15f, 1.1f},
                                 {0.10f, 0.24f, 1.0f}, {0.62f, 0.20f, 0.9f}, {0.78f, 0.30f, 1.2f}, {0.24f, 0.33f, 0.9f}};
    SolidBrush star(Color(210, 255, 205, 210));
    for (const auto& s : stars) g.FillEllipse(&star, x + s.u * w, y + s.v * h, s.r, s.r);
    // crescent moon
    float mw = w * 0.46f, mx = x + w * 0.18f, my = y + h * 0.10f;
    SolidBrush moon(Color(255, 226, 104, 108));
    g.FillEllipse(&moon, mx, my, mw, mw);
    SolidBrush cut(Color(255, 104, 22, 48));
    g.FillEllipse(&cut, mx + mw * 0.30f, my - mw * 0.10f, mw * 0.94f, mw * 0.94f);
    // silhouette hills
    {
        PointF hill1[] = {{x, y + h * 0.78f}, {x + w * 0.22f, y + h * 0.70f}, {x + w * 0.45f, y + h * 0.79f},
                          {x + w * 0.70f, y + h * 0.71f}, {x + w, y + h * 0.80f}, {x + w, y + h}, {x, y + h}};
        SolidBrush dark(Color(255, 12, 8, 20));
        g.FillPolygon(&dark, hill1, 7);
        PointF hill2[] = {{x, y + h * 0.88f}, {x + w * 0.30f, y + h * 0.82f}, {x + w * 0.62f, y + h * 0.90f},
                          {x + w, y + h * 0.85f}, {x + w, y + h}, {x, y + h}};
        SolidBrush dark2(Color(255, 7, 5, 14));
        g.FillPolygon(&dark2, hill2, 6);
    }
    // a big knight glyph as a watermark
    {
        Gdiplus::FontFamily fam(L"Segoe UI Symbol");
        Gdiplus::Font font(&fam, h * 0.34f, Gdiplus::FontStyleBold, Gdiplus::UnitPixel);
        SolidBrush br(Color(38, 255, 220, 210));
        g.DrawString(L"\u265E", 1, &font, PointF(x + w * 0.36f, y + h * 0.44f), &br);
    }
    g.ResetClip();
    GraphicsPath edge;
    add_round(edge, x, y, w, h, 16.0f);
    Pen pen(Color(110, 255, 150, 140), 1.0f);
    g.DrawPath(&pen, &edge);
}

// ---------------------------------------------------------------- title bar + sidebar
void title_btn_rects(int W, RECT& mn, RECT& cl) {
    cl = RECT{W - 10 - 32, 6, W - 10, 38};
    mn = RECT{cl.left - 34, 6, cl.left - 2, 38};
}

void draw_titlebar(Graphics& g, int W) {
    // app mark
    round_fill(g, 16.0f, 12.0f, 20.0f, 20.0f, 6.0f, col(kAccent), col(kAccent));
    tx(g, 12.0f, 12.0f, 20.0f, 20.0f, L"r1", 10.0f, true, col(RGB(8, 14, 26)), 1, 1);
    tx(g, 44.0f, 8.0f, 300.0f, 28.0f, L"r1chess AI", 14.0f, true, col(kText), 0, 1);

    RECT mn, cl;
    title_btn_rects(W, mn, cl);
    if (S.hover == ID_MIN) round_fill(g, (float)mn.left, (float)mn.top, (float)(mn.right - mn.left),
                                      (float)(mn.bottom - mn.top), 8.0f, col(kPanel2));
    if (S.hover == ID_CLOSE)
        round_fill(g, (float)cl.left, (float)cl.top, (float)(cl.right - cl.left), (float)(cl.bottom - cl.top), 8.0f,
                   col(RGB(150, 42, 52)));
    // minimize glyph
    {
        float cy = (mn.top + mn.bottom) * 0.5f, cx = (mn.left + mn.right) * 0.5f;
        round_line(g, cx - 6, cy, cx + 6, cy, col(kDim), 1.8f);
    }
    // close glyph
    {
        float cy = (cl.top + cl.bottom) * 0.5f, cx = (cl.left + cl.right) * 0.5f;
        Color xc = col(S.hover == ID_CLOSE ? RGB(255, 255, 255) : kDim);
        round_line(g, cx - 5, cy - 5, cx + 5, cy + 5, xc, 1.8f);
        round_line(g, cx - 5, cy + 5, cx + 5, cy - 5, xc, 1.8f);
    }
    S.hit[ID_MIN] = mn;
    S.hit[ID_CLOSE] = cl;
}

void draw_sidebar(Graphics& g, int H) {
    SolidBrush side_brush(col(kSide));
    g.FillRectangle(&side_brush, 0.0f, (float)kTitleH, (float)kSideW, (float)(H - kTitleH));
    Pen ln(col(kEdge), 1.0f);
    g.DrawLine(&ln, (float)kSideW, (float)kTitleH, (float)kSideW, (float)H);

    struct Tab { int id; Page page; void (*icon)(Graphics&, float, float, Color); };
    const Tab tabs[] = {{ID_TAB_HOME, P_HOME, icon_home},
                        {ID_TAB_TOGGLES, P_TOGGLES, icon_sliders},
                        {ID_TAB_HOTKEYS, P_HOTKEYS, icon_keys},
                        {ID_TAB_UPDATES, P_UPDATES, icon_update}};
    for (int i = 0; i < 4; ++i) {
        float cy = 86.0f + i * 58.0f;
        RECT r{kSideW / 2 - 22, (int)cy - 22, kSideW / 2 + 22, (int)cy + 22};
        bool active = S.page == tabs[i].page;
        if (active)
            round_fill(g, (float)r.left, (float)r.top, 44.0f, 44.0f, 12.0f, col(kAccentSoft), col(kAccent, 170));
        else if (S.hover == tabs[i].id)
            round_fill(g, (float)r.left, (float)r.top, 44.0f, 44.0f, 12.0f, col(kPanel2));
        tabs[i].icon(g, (float)kSideW / 2, cy, active ? col(kAccent) : col(kDim));
        S.hit[tabs[i].id] = r;
    }
    // exit icon at the bottom
    {
        float cy = (float)H - 44.0f;
        RECT r{kSideW / 2 - 22, (int)cy - 22, kSideW / 2 + 22, (int)cy + 22};
        if (S.hover == ID_EXIT) round_fill(g, (float)r.left, (float)r.top, 44.0f, 44.0f, 12.0f, col(kPanel2));
        icon_exit(g, (float)kSideW / 2, cy, S.hover == ID_EXIT ? col(kBad) : col(kDim));
        S.hit[ID_EXIT] = r;
    }
}

// ---------------------------------------------------------------- HOME
void draw_home(Graphics& g, int W, int H) {
    int cx = kSideW + 24, cw = W - cx - 24;
    int cy = kTitleH + 14, ch = H - cy - 46;
    round_fill(g, (float)cx, (float)cy, (float)cw, (float)ch, 18.0f, col(kPanel), col(kEdge));

    int ax = cx + 18, ay = cy + 18, aw = 260, ah = ch - 36;
    draw_art(g, (float)ax, (float)ay, (float)aw, (float)ah);

    int rx = ax + aw + 26, rw = cx + cw - 24 - rx;

    // version + "Client"
    tx(g, (float)rx, (float)(ay + 2), 200.0f, 44.0f, ws(app::kAppVersion), 34.0f, true, col(kText), 0, 0);
    tx(g, (float)rx, (float)(ay + 46), 200.0f, 20.0f, L"Client", 13.0f, true, col(kAccent), 0, 0);

    // top-right action button: LAUNCH -> / STOP
    RECT b{cx + cw - 24 - 150, ay + 4, cx + cw - 24, ay + 4 + 40};
    if (S.running)
        button(g, b, L"STOP", 2, ID_STOP);
    else
        button(g, b, L"LAUNCH  \u2192", 1, ID_LAUNCH);

    // description paragraph
    wstring desc =
        L"r1chess AI was made for you: it reads the board right from your screen, asks Stockfish for the best line "
        L"and draws blue arrows straight from the piece to the target square. A wide evaluation bar shows the score. "
        L"Everything is on by default - switch what you need in Settings.";
    tx(g, (float)rx, (float)(ay + 92), (float)rw, 150.0f, desc, 14.0f, false, col(kDim), 0, 0, true);

    // feature state line
    {
        wstring st = L"Arrows: ";
        st += S.cfg.show_arrows ? L"ON" : L"OFF";
        st += L"    Bar: ";
        st += S.cfg.show_bar ? L"ON" : L"OFF";
        st += L"    Game check: ";
        st += S.cfg.game_check ? L"ON" : L"OFF";
        tx(g, (float)rx, (float)(ay + 262), (float)rw, 20.0f, st, 12.0f, true, col(kAccentSoft), 0, 0);
    }

    // bottom: spinner + status
    int sy = cy + ch - 58;
    bool busy = S.running || S.installing;
    spinner(g, (float)rx + 12.0f, (float)sy + 22.0f, 10.0f, busy);
    tx(g, (float)rx + 34.0f, (float)sy + 8.0f, (float)rw - 34.0f, 28.0f, S.status_line, 14.0f, false,
       busy ? col(kText) : col(kDim), 0, 1);
}

// ---------------------------------------------------------------- SETTINGS (switches)
void draw_toggles(Graphics& g, int W, int H) {
    (void)H;
    int x = kSideW + 24, w = W - x - 24;
    tx(g, (float)x, 56.0f, (float)w, 32.0f, L"Settings", 22.0f, true, col(kText), 0, 0);
    tx(g, (float)x, 90.0f, (float)w, 20.0f, L"Everything is on by default. Switch what the overlay draws.", 13.0f,
       false, col(kDim), 0, 0);

    struct Row { const wchar_t* name; const wchar_t* desc; bool on; int id; };
    Row rows[3] = {
        {L"Best-move arrows", L"Blue chess.com style arrows from the piece centre to the target square centre (knight: L-shaped)",
         S.cfg.show_arrows, ID_TOGGLE_ARROWS},
        {L"Evaluation bar", L"Wide bar with the score; hidden while the site draws its own", S.cfg.show_bar, ID_TOGGLE_BAR},
        {L"Game check", L"Draw arrows only while a real game is in progress", S.cfg.game_check, ID_TOGGLE_GAME},
    };
    for (int i = 0; i < 3; ++i) {
        int ry = 122 + i * 96;
        RECT r{x, ry, x + w, ry + 84};
        round_fill(g, (float)r.left, (float)r.top, (float)(r.right - r.left), (float)(r.bottom - r.top), 14.0f,
                   col(S.hover == rows[i].id ? kPanel2 : kPanel), col(kEdge));
        tx(g, (float)(x + 22), (float)(ry + 14), 500.0f, 24.0f, rows[i].name, 15.0f, true, col(kText), 0, 0);
        tx(g, (float)(x + 22), (float)(ry + 42), (float)(w - 120), 20.0f, rows[i].desc, 12.5f, false, col(kDim), 0, 0);
        switch_ctl(g, (float)(x + w - 24 - 50), (float)(ry + 29), rows[i].on, rows[i].id);
        S.hit[rows[i].id] = r;      // click anywhere on the row
    }
}

// ---------------------------------------------------------------- HOTKEYS
struct Field {
    int id;
    const wchar_t* label;
    std::string value;
};

std::vector<Field> hotkey_fields() {
    return {
        {ID_HK_OVERLAY, L"Toggle overlay", S.cfg.hotkeys.toggle_overlay},
        {ID_HK_ARROWS, L"Toggle best-move arrows", S.cfg.hotkeys.toggle_arrows},
        {ID_HK_BAR, L"Toggle evaluation bar", S.cfg.hotkeys.toggle_bar},
        {ID_HK_SELECT, L"Select board area", S.cfg.hotkeys.select_board},
        {ID_HK_REANALYZE, L"Re-analyze now", S.cfg.hotkeys.reanalyze},
        {ID_HK_QUIT, L"Quit overlay", S.cfg.hotkeys.quit_app},
    };
}

void hotkey_rects(int W, int i, RECT& row, RECT& val) {
    int x = kSideW + 24, w = W - x - 24;
    int y = 126 + i * 60;
    row = RECT{x, y, x + w, y + 50};
    val = RECT{x + w - 240, y + 7, x + w - 12, y + 43};
}

void draw_hotkeys(Graphics& g, int W, int H) {
    (void)H;
    int x = kSideW + 24, w = W - x - 24;
    tx(g, (float)x, 56.0f, (float)w, 32.0f, L"Hotkeys", 22.0f, true, col(kText), 0, 0);
    tx(g, (float)x, 90.0f, (float)w, 20.0f, L"Global hotkeys. Click a value and type a key such as F8 or Ctrl+F8.",
       13.0f, false, col(kDim), 0, 0);
    auto fields = hotkey_fields();
    for (int i = 0; i < (int)fields.size(); ++i) {
        RECT row, val;
        hotkey_rects(W, i, row, val);
        round_fill(g, (float)row.left, (float)row.top, (float)(row.right - row.left), (float)(row.bottom - row.top),
                   12.0f, col(S.hover == fields[i].id ? kPanel2 : kPanel), col(kEdge));
        tx(g, (float)(row.left + 20), (float)row.top, 500.0f, (float)(row.bottom - row.top), fields[i].label, 14.5f,
           true, col(kText), 0, 1);
        round_fill(g, (float)val.left, (float)val.top, (float)(val.right - val.left), (float)(val.bottom - val.top),
                   8.0f, col(kPanel2), col(kAccentSoft));
        bool editing = S.edit && S.edit_id == fields[i].id;
        if (!editing)
            tx(g, (float)(val.left + 12), (float)val.top, (float)(val.right - val.left - 20),
               (float)(val.bottom - val.top), ws(fields[i].value), 14.0f, false, col(kText), 0, 1);
        S.hit[fields[i].id] = val;
    }
}

// ---------------------------------------------------------------- UPDATES
void draw_updates(Graphics& g, int W, int H) {
    (void)H;
    int x = kSideW + 24, w = W - x - 24;

    tx(g, (float)x, 56.0f, (float)w, 32.0f, L"Updates", 22.0f, true, col(kText), 0, 0);
    tx(g, (float)x, 90.0f, (float)w, 20.0f, L"Auto-update from the GitHub release", 13.0f, false, col(kDim), 0, 0);

    round_fill(g, (float)x, 122.0f, (float)w, 80.0f, 14.0f, col(kPanel), col(kEdge));
    tx(g, (float)(x + 22), 134.0f, 300.0f, 18.0f, L"INSTALLED VERSION", 11.0f, true, col(kDim), 0, 0);
    tx(g, (float)(x + 22), 154.0f, 400.0f, 36.0f, wstring(L"r1chess AI ") + ws(app::kAppVersion), 22.0f, true,
       col(kText), 0, 0);

    round_fill(g, (float)x, 214.0f, (float)w, 80.0f, 14.0f, col(kPanel), col(kEdge));
    tx(g, (float)(x + 22), 226.0f, 300.0f, 18.0f, L"UPDATE STATUS", 11.0f, true, col(kDim), 0, 0);
    wstring st = S.upd_status.empty() ? L"Not checked yet" : ws(S.upd_status);
    Color stc = col(kText);
    if (S.update_found) stc = col(kGood);
    if (S.upd_status.find("failed") != std::string::npos || S.upd_status.find("error") != std::string::npos)
        stc = col(kBad);
    tx(g, (float)(x + 22), 248.0f, (float)(w - 44), 30.0f, st, 14.0f, false, stc, 0, 0);

    if (S.progress >= 0) {
        float bx = (float)x, by = 306.0f, bw = (float)w, bh = 12.0f;
        round_fill(g, bx, by, bw, bh, 6.0f, col(kPanel2), col(kEdge));
        float fw = (bw - 4.0f) * (float)(S.progress > 1000 ? 1000 : S.progress) / 1000.0f;
        if (fw > 1.0f) round_fill(g, bx + 2.0f, by + 2.0f, fw, bh - 4.0f, 4.0f, col(kAccent), col(kAccent));
    }

    RECT bc{x, 334, x + 210, 334 + 42};
    button(g, bc, L"CHECK FOR UPDATES", 0, ID_CHECK, !S.installing);
    RECT bi{x + 222, 334, x + 432, 334 + 42};
    button(g, bi, L"INSTALL UPDATE", 1, ID_INSTALL, S.update_found && !S.installing);

    RECT cb{x, 396, x + 26, 396 + 22};
    round_fill(g, (float)cb.left, (float)cb.top, 22.0f, 22.0f, 6.0f, S.auto_check ? col(kAccent) : col(kPanel2),
               S.auto_check ? col(kAccent) : col(kEdge));
    if (S.auto_check) {
        Pen pen(col(RGB(8, 14, 26)), 2.2f);
        pen.SetStartCap(Gdiplus::LineCapRound);
        pen.SetEndCap(Gdiplus::LineCapRound);
        g.DrawLine(&pen, (float)cb.left + 5.0f, (float)cb.top + 11.0f, (float)cb.left + 9.5f, (float)cb.top + 16.0f);
        g.DrawLine(&pen, (float)cb.left + 9.5f, (float)cb.top + 16.0f, (float)cb.left + 17.0f, (float)cb.top + 6.0f);
    }
    tx(g, (float)(x + 34), (float)cb.top, 400.0f, 22.0f, L"Check for updates when the launcher starts", 14.0f, false,
       col(kText), 0, 1);
    S.hit[ID_AUTOCHECK] = RECT{x, 390, x + 420, 424};

    tx(g, (float)x, 440.0f, (float)w, 60.0f,
       L"The launcher downloads the official installer from the GitHub release, verifies its SHA-256 and runs it "
       L"silently. Your settings stay untouched.",
       12.5f, false, col(kDim), 0, 0, true);
}

// ---------------------------------------------------------------- paint
void paint(HDC dc, int W, int H) {
    S.hit.clear();
    HBRUSH bb = CreateSolidBrush(kBg);
    RECT all{0, 0, W, H};
    FillRect(dc, &all, bb);
    DeleteObject(bb);

    Graphics gr(dc);
    gr.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
    gr.SetPixelOffsetMode(Gdiplus::PixelOffsetModeHighQuality);
    gr.SetTextRenderingHint(Gdiplus::TextRenderingHintClearTypeGridFit);

    draw_titlebar(gr, W);
    draw_sidebar(gr, H);

    switch (S.page) {
        case P_HOME: draw_home(gr, W, H); break;
        case P_TOGGLES: draw_toggles(gr, W, H); break;
        case P_HOTKEYS: draw_hotkeys(gr, W, H); break;
        case P_UPDATES: draw_updates(gr, W, H); break;
    }

    // footer
    tx(gr, (float)(kSideW + 24), (float)(H - 34), 500.0f, 20.0f,
       S.footer_msg.empty() ? wstring(L"github.com/haloquit32-lgtm/r1_ai_chess") : S.footer_msg, 11.5f, false,
       col(kDim), 0, 1);
    tx(gr, (float)(W - 24 - 160), (float)(H - 34), 160.0f, 20.0f, wstring(L"v") + ws(app::kAppVersion), 11.5f, true,
       col(kDim), 2, 1);
    gr.Flush();
}

void repaint() {
    if (S.hwnd) InvalidateRect(S.hwnd, nullptr, FALSE);
}

// ---------------------------------------------------------------- edit control (hotkeys)
void commit_edit() {
    if (!S.edit) return;
    wchar_t buf[128] = L"";
    GetWindowTextW(S.edit, buf, 128);
    std::string v = win::narrow(buf);
    int id = S.edit_id;
    DestroyWindow(S.edit);
    S.edit = nullptr;
    S.edit_id = 0;
    if (v.empty()) { repaint(); return; }
    switch (id) {
        case ID_HK_OVERLAY: S.cfg.hotkeys.toggle_overlay = v; break;
        case ID_HK_ARROWS: S.cfg.hotkeys.toggle_arrows = v; break;
        case ID_HK_BAR: S.cfg.hotkeys.toggle_bar = v; break;
        case ID_HK_SELECT: S.cfg.hotkeys.select_board = v; break;
        case ID_HK_REANALYZE: S.cfg.hotkeys.reanalyze = v; break;
        case ID_HK_QUIT: S.cfg.hotkeys.quit_app = v; break;
        default: repaint(); return;
    }
    int vk = 0, mods = 0;
    if (!cfg::parse_hotkey(v, vk, mods)) {
        S.footer_msg = L"Hotkey not recognized: " + ws(v) + L" (examples: F8, Ctrl+F8, Shift+Q)";
    } else {
        cfg::save(win::config_path(), S.cfg);
        S.footer_msg = L"Saved: " + ws(win::config_path());
    }
    repaint();
}

LRESULT CALLBACK edit_sub(HWND h, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR, DWORD_PTR) {
    if (msg == WM_KEYDOWN) {
        if (wp == VK_RETURN) {
            SetFocus(GetParent(h));
            return 0;
        }
        if (wp == VK_ESCAPE) {
            S.edit_id = 0;                 // cancel: ignore the text
            SetFocus(GetParent(h));
            return 0;
        }
    }
    return DefSubclassProc(h, msg, wp, lp);
}

void begin_edit(int id, RECT r, const std::string& value) {
    commit_edit();
    S.edit_id = id;
    S.edit = CreateWindowExW(0, L"EDIT", ws(value).c_str(), WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL, r.left + 8, r.top + 5,
                             r.right - r.left - 16, r.bottom - r.top - 10, S.hwnd, (HMENU)(INT_PTR)9000, nullptr,
                             nullptr);
    SendMessageW(S.edit, WM_SETFONT, (WPARAM)S.f_edit, TRUE);
    SendMessageW(S.edit, EM_SETSEL, 0, -1);
    SetWindowSubclass(S.edit, edit_sub, 1, 0);
    SetFocus(S.edit);
}

// ---------------------------------------------------------------- actions
void start_overlay() {
    if (S.running) return;
    std::string exe = win::exe_dir() + "\\chessvlm.exe";
    if (!win::file_exists(exe)) {
        S.footer_msg = L"chessvlm.exe not found next to the launcher";
        repaint();
        return;
    }
    cfg::save(win::config_path(), S.cfg);            // the overlay reads the switches
    std::wstring cmd = L"\"" + win::widen(exe) + L"\" --overlay";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring cwd = win::widen(win::exe_dir());
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE, nullptr, cwd.c_str(), &si,
                       &pi)) {
        if (S.proc) CloseHandle(S.proc);
        S.proc = pi.hProcess;
        CloseHandle(pi.hThread);
        S.running = true;
        S.status_line = L"Client is running";
        S.footer_msg.clear();
    } else {
        S.footer_msg = L"Cannot start chessvlm.exe (" + std::to_wstring(GetLastError()) + L")";
    }
    repaint();
}

void stop_overlay() {
    if (S.proc) {
        TerminateProcess(S.proc, 0);
        CloseHandle(S.proc);
        S.proc = nullptr;
    }
    S.running = false;
    S.status_line = L"Ready";
    repaint();
}

void start_update_check() {
    if (S.installing) return;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        S.upd_status = "Checking GitHub for the latest release...";
        S.update_found = false;
    }
    S.progress = -1;
    repaint();
    std::thread([] {
        std::string body, err, ver;
        std::string url = std::string("https://api.github.com/repos/") + app::kRepo + "/releases/latest";
        bool ok = http::get_string(url, body, &err) && app::parse_release_tag(body, ver);
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(S.mu);
                S.upd_status = "Update check failed: " + (err.empty() ? std::string("no release info") : err);
                S.update_found = false;
            }
            PostMessageW(S.hwnd, WM_UPD, 2, 0);
            return;
        }
        bool newer = app::is_newer(ver, app::kAppVersion);
        app::Release inst;
        bool have_inst = newer && app::parse_installer_asset(body, ver, inst);
        {
            std::lock_guard<std::mutex> lk(S.mu);
            S.latest_version = ver;
            S.update_found = newer && have_inst;
            if (!newer) S.upd_status = "You have the latest version (v" + std::string(app::kAppVersion) + ")";
            else if (!have_inst) S.upd_status = "v" + ver + " is out, but the release has no installer asset";
            else S.upd_status = "Update available: v" + ver + " (installed v" + kAppVersion_() + ")";
            if (S.update_found) S.installer = inst;
        }
        PostMessageW(S.hwnd, WM_UPD, S.update_found ? 1 : 0, 0);
    }).detach();
}

std::string kAppVersion_() { return app::kAppVersion; }

void install_update() {
    app::Release rel;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        if (!S.update_found) return;
        rel = S.installer;
    }
    S.installing = true;
    S.progress = 0;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        S.upd_status = "Downloading " + rel.asset_name + "...";
    }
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
                                          PostMessageW(S.hwnd, WM_PROG, (WPARAM)permille, 0);
                                      },
                                      &err);
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(S.mu);
                S.installing = false;
                S.progress = -1;
                S.upd_status = "Download failed: " + err;
            }
            PostMessageW(S.hwnd, WM_INSTALL_DONE, 0, 0);
            return;
        }
        std::string want = rel.sha256;
        if (want.rfind("need:", 0) == 0) {
            std::string body;
            if (http::get_string(want.substr(5), body)) {
                size_t i = 0;
                want.clear();
                while (i < body.size() && want.size() < 64 && std::isxdigit((unsigned char)body[i]))
                    want += (char)std::tolower((unsigned char)body[i++]);
            } else {
                want.clear();
            }
        }
        bool verified = false;
        if (!want.empty()) {
            std::string got;
            verified = app::sha256_file(dest, got) && got == want;
        }
        if (!want.empty() && !verified) {
            {
                std::lock_guard<std::mutex> lk(S.mu);
                S.installing = false;
                S.progress = -1;
                S.upd_status = "SHA-256 mismatch, installer deleted";
            }
            DeleteFileW(win::widen(dest).c_str());
            PostMessageW(S.hwnd, WM_INSTALL_DONE, 0, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(S.mu);
            S.upd_status = "Running the installer (silent)...";
        }
        PostMessageW(S.hwnd, WM_PROG, (WPARAM)-1, 0);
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
            std::lock_guard<std::mutex> lk(S.mu);
            S.installing = false;
            S.progress = -1;
            S.update_found = false;
            S.upd_status = started && code == 0
                               ? "Installed v" + rel.version + ". Restart the launcher to use it."
                               : "Installer failed (code " + std::to_string(code) + ")";
        }
        PostMessageW(S.hwnd, WM_INSTALL_DONE, started && code == 0 ? 1 : 0, 0);
    }).detach();
}

// ---------------------------------------------------------------- clicks
void click(int id) {
    int W = kWinW;
    RECT cr;
    if (S.hwnd && GetClientRect(S.hwnd, &cr)) W = cr.right;
    switch (id) {
        case ID_TAB_HOME: S.page = P_HOME; break;
        case ID_TAB_TOGGLES: S.page = P_TOGGLES; break;
        case ID_TAB_HOTKEYS: S.page = P_HOTKEYS; break;
        case ID_TAB_UPDATES: S.page = P_UPDATES; break;
        case ID_MIN: ShowWindow(S.hwnd, SW_MINIMIZE); return;
        case ID_CLOSE: PostMessageW(S.hwnd, WM_CLOSE, 0, 0); return;
        case ID_EXIT: PostMessageW(S.hwnd, WM_CLOSE, 0, 0); return;
        case ID_LAUNCH: start_overlay(); return;
        case ID_STOP: stop_overlay(); return;
        case ID_TOGGLE_ARROWS:
            S.cfg.show_arrows = !S.cfg.show_arrows;
            cfg::save(win::config_path(), S.cfg);
            S.footer_msg = wstring(L"Best-move arrows ") + (S.cfg.show_arrows ? L"ON" : L"OFF");
            break;
        case ID_TOGGLE_BAR:
            S.cfg.show_bar = !S.cfg.show_bar;
            cfg::save(win::config_path(), S.cfg);
            S.footer_msg = wstring(L"Evaluation bar ") + (S.cfg.show_bar ? L"ON" : L"OFF");
            break;
        case ID_TOGGLE_GAME:
            S.cfg.game_check = !S.cfg.game_check;
            cfg::save(win::config_path(), S.cfg);
            S.footer_msg = wstring(L"Game check ") + (S.cfg.game_check ? L"ON" : L"OFF");
            break;
        case ID_CHECK: start_update_check(); return;
        case ID_INSTALL: install_update(); return;
        case ID_AUTOCHECK: S.auto_check = !S.auto_check; break;
        case ID_HK_OVERLAY:
        case ID_HK_ARROWS:
        case ID_HK_BAR:
        case ID_HK_SELECT:
        case ID_HK_REANALYZE:
        case ID_HK_QUIT: {
            auto fields = hotkey_fields();
            int idx = id - ID_HK_OVERLAY;
            if (idx >= 0 && idx < (int)fields.size()) {
                RECT row, val;
                hotkey_rects(W, idx, row, val);
                begin_edit(id, val, fields[idx].value);
            }
            return;
        }
        default: return;
    }
    repaint();
}

// ---------------------------------------------------------------- window
LRESULT CALLBACK wnd_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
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
            if (!S.edit_brush) S.edit_brush = CreateSolidBrush(kPanel2);
            return (LRESULT)S.edit_brush;
        }
        case WM_NCHITTEST: {
            POINT p{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            ScreenToClient(h, &p);
            RECT cr;
            GetClientRect(h, &cr);
            if (p.y < kTitleH) {
                RECT mn, cl;
                title_btn_rects(cr.right, mn, cl);
                if (PtInRect(&mn, p) || PtInRect(&cl, p)) return HTCLIENT;
                return HTCAPTION;            // drag the window by the title bar
            }
            return HTCLIENT;
        }
        case WM_NCLBUTTONDBLCLK:
            return 0;            // no maximize on a double click of the custom title bar
        case WM_LBUTTONDOWN: {
            POINT p{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            if (S.edit) {
                RECT er;
                GetWindowRect(S.edit, &er);
                POINT sp{p.x, p.y};
                ClientToScreen(h, &sp);
                if (!PtInRect(&er, sp)) commit_edit();
            }
            for (const auto& kv : S.hit)
                if (PtInRect(&kv.second, p)) { click(kv.first); break; }
            return 0;
        }
        case WM_MOUSEMOVE: {
            POINT p{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            int id = 0;
            for (const auto& kv : S.hit)
                if (PtInRect(&kv.second, p)) { id = kv.first; break; }
            if (id != S.hover) {
                S.hover = id;
                repaint();
            }
            TRACKMOUSEEVENT tme{};
            tme.cbSize = sizeof(tme);
            tme.dwFlags = TME_LEAVE;
            tme.hwndTrack = h;
            TrackMouseEvent(&tme);
            return 0;
        }
        case WM_MOUSELEAVE:
            if (S.hover) { S.hover = 0; repaint(); }
            return 0;
        case WM_COMMAND: {
            int id = LOWORD(wp), code = HIWORD(wp);
            if (id == 9000 && code == EN_KILLFOCUS) { commit_edit(); repaint(); }
            return 0;
        }
        case WM_TIMER: {
            bool need_paint = false;
            if (S.running && S.proc && WaitForSingleObject(S.proc, 0) == WAIT_OBJECT_0) {
                CloseHandle(S.proc);
                S.proc = nullptr;
                S.running = false;
                S.status_line = L"Ready";
                need_paint = true;
            }
            if (S.running || S.installing) {
                S.spin += 9.0f;
                if (S.spin > 360.0f) S.spin -= 360.0f;
                need_paint = true;
            }
            if (need_paint) repaint();
            return 0;
        }
        case WM_UPD:
            repaint();
            return 0;
        case WM_PROG: {
            int p = (int)wp;
            if (p < 0) { S.installing = false; S.progress = -1; }
            else S.progress = p;
            repaint();
            return 0;
        }
        case WM_INSTALL_DONE:
            S.installing = false;
            S.progress = -1;
            repaint();
            return 0;
        case WM_DESTROY:
            if (S.proc) TerminateProcess(S.proc, 0);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

}  // namespace

int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int) {
    Gdiplus::GdiplusStartupInput gsin;
    ULONG_PTR gtok = 0;
    Gdiplus::GdiplusStartup(&gtok, &gsin, nullptr);

    S.cfg = cfg::load(win::config_path());
    if (S.cfg.engine.path.empty()) {
        std::string sf = win::find_stockfish();
        if (!sf.empty()) S.cfg.engine.path = sf;
    }
    S.f_edit = CreateFontW(-15, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW | CS_DROPSHADOW;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = nullptr;
    wc.lpszClassName = L"R1ChessLauncher";
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    RegisterClassExW(&wc);

    HWND h = CreateWindowExW(WS_EX_APPWINDOW, wc.lpszClassName, L"r1chess AI", WS_POPUP | WS_MINIMIZEBOX, CW_USEDEFAULT, CW_USEDEFAULT,
                             kWinW, kWinH, nullptr, nullptr, inst, nullptr);
    if (!h) {
        Gdiplus::GdiplusShutdown(gtok);
        return 1;
    }
    S.hwnd = h;
    ShowWindow(h, SW_SHOW);
    UpdateWindow(h);
    SetTimer(h, 1, 60, nullptr);

    if (S.auto_check && !S.checked_once) {
        S.checked_once = true;
        start_update_check();
    }

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    Gdiplus::GdiplusShutdown(gtok);
    return 0;
}
