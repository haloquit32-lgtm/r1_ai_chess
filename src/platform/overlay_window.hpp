// overlay_window.hpp — click-through topmost layered window drawing the blue arrows and
// the evaluation bar with GDI+ (anti-aliased, per-pixel alpha).
#pragma once

#include "core/arrow.hpp"
#include "core/evalbar.hpp"
#include "core/pipeline.hpp"
#include "win_util.hpp"

namespace win {

class OverlayWindow {
public:
    bool create(HINSTANCE inst);
    void destroy();
    HWND hwnd() const { return hwnd_; }
    bool visible() const;

    // Renders the current state. (ox, oy) = virtual screen origin in screen pixels.
    void render(const app::OverlayState& st, int ox, int oy);
    void hide();

private:
    void ensure_bitmap(int w, int h);

    HWND hwnd_ = nullptr;
    HDC memdc_ = nullptr;
    HBITMAP bmp_ = nullptr;
    void* bits_ = nullptr;
    int w_ = 0, h_ = 0;
    ULONG_PTR gdip_ = 0;
};

}  // namespace win
