#include "select_region.hpp"

#include <windowsx.h>

#include <algorithm>
#include <cstring>

namespace win {

namespace {
struct SelState {
    bool dragging = false;
    POINT a{0, 0}, b{0, 0};
    bool done = false;
    bool cancel = false;
};

SelState g_sel;

void sel_paint(HWND h) {
    PAINTSTRUCT ps;
    HDC dc = BeginPaint(h, &ps);
    RECT rc;
    GetClientRect(h, &rc);
    HDC mem = CreateCompatibleDC(dc);
    HBITMAP bmp = CreateCompatibleBitmap(dc, rc.right, rc.bottom);
    SelectObject(mem, bmp);
    HBRUSH dim = CreateSolidBrush(RGB(8, 12, 18));
    FillRect(mem, &rc, dim);
    DeleteObject(dim);
    if (g_sel.dragging) {
        RECT r{std::min(g_sel.a.x, g_sel.b.x), std::min(g_sel.a.y, g_sel.b.y), std::max(g_sel.a.x, g_sel.b.x),
               std::max(g_sel.a.y, g_sel.b.y)};
        HPEN pen = CreatePen(PS_SOLID, 2, RGB(34, 211, 238));
        HGDIOBJ old = SelectObject(mem, pen);
        HGDIOBJ ob = SelectObject(mem, GetStockObject(NULL_BRUSH));
        Rectangle(mem, r.left, r.top, r.right, r.bottom);
        SelectObject(mem, ob);
        SelectObject(mem, old);
        DeleteObject(pen);
    }
    SetTextColor(mem, RGB(226, 232, 240));
    SetBkMode(mem, TRANSPARENT);
    HFONT f = CreateFontW(-22, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    HGDIOBJ of = SelectObject(mem, f);
    RECT tr{0, 20, rc.right, 60};
    DrawTextW(mem, L"Drag a rectangle over the chess board. Esc cancels.", -1, &tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    SelectObject(mem, of);
    DeleteObject(f);
    BitBlt(dc, 0, 0, rc.right, rc.bottom, mem, 0, 0, SRCCOPY);
    DeleteObject(bmp);
    DeleteDC(mem);
    EndPaint(h, &ps);
}

LRESULT CALLBACK sel_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_LBUTTONDOWN:
            g_sel.dragging = true;
            g_sel.a = g_sel.b = {(int)GET_X_LPARAM(lp), (int)GET_Y_LPARAM(lp)};
            SetCapture(h);
            InvalidateRect(h, nullptr, TRUE);
            return 0;
        case WM_MOUSEMOVE:
            if (g_sel.dragging) {
                g_sel.b = {(int)GET_X_LPARAM(lp), (int)GET_Y_LPARAM(lp)};
                InvalidateRect(h, nullptr, TRUE);
            }
            return 0;
        case WM_LBUTTONUP:
            if (g_sel.dragging) {
                g_sel.b = {(int)GET_X_LPARAM(lp), (int)GET_Y_LPARAM(lp)};
                g_sel.dragging = false;
                ReleaseCapture();
                g_sel.done = true;
                PostMessageW(h, WM_CLOSE, 0, 0);
            }
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) {
                g_sel.cancel = true;
                PostMessageW(h, WM_CLOSE, 0, 0);
            }
            return 0;
        case WM_PAINT:
            sel_paint(h);
            return 0;
        case WM_CLOSE:
            DestroyWindow(h);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}
}  // namespace

RegionResult select_region(HINSTANCE inst, int vx, int vy, int vw, int vh) {
    g_sel = SelState{};
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = sel_proc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_CROSS);
    wc.lpszClassName = L"ChessVLMSelectRegion";
    RegisterClassExW(&wc);
    HWND h = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, wc.lpszClassName, L"Select board area", WS_POPUP, vx, vy,
                             vw, vh, nullptr, nullptr, inst, nullptr);
    ShowWindow(h, SW_SHOW);
    SetForegroundWindow(h);
    SetFocus(h);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    RegionResult r;
    r.ok = g_sel.done && !g_sel.cancel;
    if (r.ok) {
        r.rect.left = vx + std::min(g_sel.a.x, g_sel.b.x);
        r.rect.top = vy + std::min(g_sel.a.y, g_sel.b.y);
        r.rect.right = vx + std::max(g_sel.a.x, g_sel.b.x);
        r.rect.bottom = vy + std::max(g_sel.a.y, g_sel.b.y);
        if (r.rect.right - r.rect.left < 80 || r.rect.bottom - r.rect.top < 80) r.ok = false;
    }
    return r;
}

}  // namespace win
