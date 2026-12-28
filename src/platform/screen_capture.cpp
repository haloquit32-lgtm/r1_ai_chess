#include "screen_capture.hpp"

namespace win {

ScreenRect ScreenCapture::virtual_screen() {
    ScreenRect r;
    r.x = GetSystemMetrics(SM_XVIRTUALSCREEN);
    r.y = GetSystemMetrics(SM_YVIRTUALSCREEN);
    r.w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
    r.h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
    return r;
}

void ScreenCapture::ensure(int w, int h) {
    if (mem_ && w == w_ && h == h_) return;
    if (screen_ == nullptr) screen_ = GetDC(nullptr);
    if (mem_) { DeleteObject(bmp_); DeleteDC(mem_); }
    mem_ = CreateCompatibleDC(screen_);
    bmp_ = CreateCompatibleBitmap(screen_, w, h);
    SelectObject(mem_, bmp_);
    w_ = w;
    h_ = h;
}

img::Image ScreenCapture::grab(ScreenRect r) {
    if (r.w <= 0 || r.h <= 0) {
        r = virtual_screen();
        if (r.w <= 0) r.w = GetSystemMetrics(SM_CXSCREEN);
        if (r.h <= 0) r.h = GetSystemMetrics(SM_CYSCREEN);
    }
    ensure(r.w, r.h);
    BitBlt(mem_, 0, 0, r.w, r.h, screen_, r.x, r.y, SRCCOPY | CAPTUREBLT);

    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = r.w;
    bi.bmiHeader.biHeight = -r.h;              // top-down
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    img::Image out(r.w, r.h, 3);
    std::vector<uint8_t> tmp((size_t)r.w * r.h * 4);
    GetDIBits(mem_, bmp_, 0, (UINT)r.h, tmp.data(), &bi, DIB_RGB_COLORS);
    for (size_t i = 0, n = (size_t)r.w * r.h; i < n; ++i) {
        out.data[i * 3 + 0] = tmp[i * 4 + 0];   // B
        out.data[i * 3 + 1] = tmp[i * 4 + 1];   // G
        out.data[i * 3 + 2] = tmp[i * 4 + 2];   // R
    }
    return out;
}

ScreenCapture::~ScreenCapture() {
    if (bmp_) DeleteObject(bmp_);
    if (mem_) DeleteDC(mem_);
    if (screen_) ReleaseDC(nullptr, screen_);
}

}  // namespace win
