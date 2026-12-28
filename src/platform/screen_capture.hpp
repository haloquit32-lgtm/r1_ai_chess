// screen_capture.hpp — grabs the desktop (virtual screen: all monitors) into a BGR image.
#pragma once

#include "core/image.hpp"
#include "win_util.hpp"

namespace win {

struct ScreenRect {
    int x = 0, y = 0, w = 0, h = 0;
};

class ScreenCapture {
public:
    // Virtual screen rect (x,y,w,h)
    static ScreenRect virtual_screen();

    // Captures the given screen rect (0,0,0,0 = the whole virtual screen).
    img::Image grab(ScreenRect r = {});
    ~ScreenCapture();

private:
    void ensure(int w, int h);

    HDC screen_ = nullptr;
    HDC mem_ = nullptr;
    HBITMAP bmp_ = nullptr;
    int w_ = 0, h_ = 0;
};

}  // namespace win
