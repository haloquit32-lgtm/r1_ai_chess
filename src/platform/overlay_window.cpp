#include "overlay_window.hpp"

#include <objidl.h>
#include <cstring>

namespace gdiplus {
using std::min;
using std::max;
}
#include <gdiplus.h>

namespace win {

namespace {

const wchar_t* kOverlayClass = L"ChessVLMOverlayWindow";

LRESULT CALLBACK overlay_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCHITTEST) return HTTRANSPARENT;
    return DefWindowProcW(h, msg, wp, lp);
}

void add_poly(Gdiplus::GraphicsPath& path, const std::vector<geom::Pt>& pts, float ox, float oy) {
    if (pts.size() < 3) return;
    std::vector<Gdiplus::PointF> p;
    p.reserve(pts.size());
    for (const auto& pt : pts) p.emplace_back(pt.x + ox, pt.y + oy);
    path.AddPolygon(p.data(), (INT)p.size());
}

}  // namespace

bool OverlayWindow::create(HINSTANCE inst) {
    if (hwnd_) return true;
    if (!gdip_) {
        Gdiplus::GdiplusStartupInput si;
        Gdiplus::GdiplusStartup(&gdip_, &si, nullptr);
    }
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = overlay_proc;
    wc.hInstance = inst;
    wc.lpszClassName = kOverlayClass;
    RegisterClassExW(&wc);
    hwnd_ = CreateWindowExW(WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                            kOverlayClass, L"r1chess AI Overlay", WS_POPUP, 0, 0, 10, 10, nullptr, nullptr, inst, nullptr);
    if (!hwnd_) return false;
    ShowWindow(hwnd_, SW_HIDE);
    return true;
}

void OverlayWindow::destroy() {
    if (bmp_) { DeleteObject(bmp_); bmp_ = nullptr; }
    if (memdc_) { DeleteDC(memdc_); memdc_ = nullptr; }
    if (hwnd_) { DestroyWindow(hwnd_); hwnd_ = nullptr; }
    bits_ = nullptr; w_ = h_ = 0;
}

bool OverlayWindow::visible() const { return hwnd_ && IsWindowVisible(hwnd_); }

void OverlayWindow::hide() {
    if (hwnd_) ShowWindow(hwnd_, SW_HIDE);
}

void OverlayWindow::ensure_bitmap(int w, int h) {
    if (bmp_ && w == w_ && h == h_) return;
    if (bmp_) { DeleteObject(bmp_); bmp_ = nullptr; }
    if (!memdc_) memdc_ = CreateCompatibleDC(nullptr);
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    bmp_ = CreateDIBSection(memdc_, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    SelectObject(memdc_, bmp_);
    bits_ = bits;
    w_ = w; h_ = h;
}

void OverlayWindow::render(const app::OverlayState& st, int ox, int oy) {
    if (!hwnd_ || !st.show_overlay) { hide(); return; }
    RECT vr;
    vr.left = GetSystemMetrics(SM_XVIRTUALSCREEN);
    vr.top = GetSystemMetrics(SM_YVIRTUALSCREEN);
    vr.right = vr.left + GetSystemMetrics(SM_CXVIRTUALSCREEN);
    vr.bottom = vr.top + GetSystemMetrics(SM_CYVIRTUALSCREEN);
    int w = std::max(1, (int)(vr.right - vr.left)), h = std::max(1, (int)(vr.bottom - vr.top));
    ensure_bitmap(w, h);
    if (!bits_) return;
    std::memset(bits_, 0, (size_t)w * h * 4);

    {
        Gdiplus::Graphics g(memdc_);
        g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        g.SetPixelOffsetMode(Gdiplus::PixelOffsetModeHighQuality);
        g.SetTextRenderingHint(Gdiplus::TextRenderingHintAntiAliasGridFit);
        g.Clear(Gdiplus::Color(0, 0, 0, 0));

        // --- blue best-move arrows (only these)
        for (const auto& d : st.arrows) {
            Gdiplus::SolidBrush brush(Gdiplus::Color(238, d.color.r, d.color.g, d.color.b));
            Gdiplus::GraphicsPath path;
            add_poly(path, d.shape.shaft, (float)ox, (float)oy);
            add_poly(path, d.shape.head, (float)ox, (float)oy);
            path.SetFillMode(Gdiplus::FillModeWinding);
            g.FillPath(&brush, &path);
        }

        // --- evaluation bar: 2x wide, white from the bottom, digits top/bottom
        if (st.show_bar && st.bar.valid && !st.site_bar) {
            const evalbar::Rect& r = st.bar.rect;
            float x0 = (float)(r.x0 + ox), y0 = (float)(r.y0 + oy);
            float bw = (float)r.w(), bh = (float)r.h();
            if (bw >= 2 && bh >= 10) {
                Gdiplus::SolidBrush dark(Gdiplus::Color(235, 48, 46, 43));
                Gdiplus::SolidBrush white(Gdiplus::Color(240, 245, 245, 245));
                float white_h = (float)(st.bar.white_share * bh);
                float split = y0 + bh - white_h;
                g.FillRectangle(&dark, x0, y0, bw, bh);
                g.FillRectangle(&white, x0, split, bw, white_h);
                Gdiplus::Pen edge(Gdiplus::Color(160, 20, 20, 20), 1.0f);
                g.DrawRectangle(&edge, x0, y0, bw, bh);

                // score digits: White winning -> bottom, Black winning -> top
                if (!st.bar.label.empty()) {
                    float fs = std::max(13.0f, std::min(26.0f, bh / 22.0f));
                    Gdiplus::FontFamily fam(L"Segoe UI");
                    Gdiplus::Font font(&fam, fs, Gdiplus::FontStyleBold, Gdiplus::UnitPixel);
                    Gdiplus::StringFormat fmt;
                    fmt.SetAlignment(Gdiplus::StringAlignmentNear);
                    fmt.SetLineAlignment(Gdiplus::StringAlignmentNear);
                    std::wstring wlabel = win::widen(st.bar.label);
                    Gdiplus::RectF bb;
                    g.MeasureString(wlabel.c_str(), (INT)wlabel.size(), &font, Gdiplus::PointF(0, 0), &bb);
                    float tx = x0 - bb.Width - 6;                 // left of the bar
                    if (tx < (float)ox + 2) tx = x0 + bw + 6;   // no room on the left -> right side
                    float ty = st.bar.label_top ? y0 + 2 : (y0 + bh - bb.Height - 2);
                    Gdiplus::SolidBrush plate(Gdiplus::Color(205, 12, 14, 18));
                    g.FillRectangle(&plate, tx - 4, ty - 2, bb.Width + 8, bb.Height + 4);
                    bool on_white = !st.bar.label_top;       // digits sit over the white part at the bottom
                    Gdiplus::SolidBrush txt(on_white ? Gdiplus::Color(255, 15, 15, 15) : Gdiplus::Color(255, 245, 245, 245));
                    g.DrawString(wlabel.c_str(), (INT)wlabel.size(), &font, Gdiplus::PointF(tx, ty), &txt);
                }
            }
        }
    }

    POINT pt_dst{0, 0}, pt_src{0, 0};
    SIZE sz{w, h};
    BLENDFUNCTION bf{};
    bf.BlendOp = AC_SRC_OVER;
    bf.SourceConstantAlpha = 255;
    bf.AlphaFormat = AC_SRC_ALPHA;
    SetWindowPos(hwnd_, HWND_TOPMOST, vr.left, vr.top, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW);
    UpdateLayeredWindow(hwnd_, nullptr, &pt_dst, &sz, memdc_, &pt_src, 0, &bf, ULW_ALPHA);
}

}  // namespace win
