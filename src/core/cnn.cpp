#include "cnn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace vision {

namespace {

template <typename T>
T rd(const std::vector<uint8_t>& b, size_t off) {
    T v{};
    if (off + sizeof(T) <= b.size()) std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

// conv 3x3 "same" (zero padding), layout x[ic][y][x], w[oc][ic][ky][kx]
void conv3x3(const float* x, int ic, int h, int w, const float* ww, const float* b, int oc,
             std::vector<float>& out) {
    out.assign((size_t)oc * h * w, 0.0f);
    for (int o = 0; o < oc; ++o) {
        float* oplane = out.data() + (size_t)o * h * w;
        for (int i = 0; i < ic; ++i) {
            const float* wplane = ww + ((size_t)o * ic + i) * 9;
            const float* xplane = x + (size_t)i * h * w;
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    float wv = wplane[ky * 3 + kx];
                    if (wv == 0.0f) continue;
                    for (int y = 0; y < h; ++y) {
                        int sy = y + ky - 1;
                        if (sy < 0 || sy >= h) continue;
                        const float* xr = xplane + (size_t)sy * w;
                        float* orow = oplane + (size_t)y * w;
                        for (int x0 = 0; x0 < w; ++x0) {
                            int sx = x0 + kx - 1;
                            if (sx < 0 || sx >= w) continue;
                            orow[x0] += wv * xr[sx];
                        }
                    }
                }
            }
            for (int k = 0; k < h * w; ++k) oplane[k] += b[o] / ic;   // bias spread over inputs (sums to b[o])
        }
    }
}

void relu(std::vector<float>& v) {
    for (float& x : v) x = x > 0 ? x : 0;
}

void maxpool2(std::vector<float>& v, int ch, int h, int w, int& oh, int& ow) {
    oh = h / 2;
    ow = w / 2;
    std::vector<float> o((size_t)ch * oh * ow);
    for (int c = 0; c < ch; ++c)
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) {
                float m = v[(size_t)c * h * w + (size_t)(2 * y) * w + 2 * x];
                m = std::max(m, v[(size_t)c * h * w + (size_t)(2 * y) * w + 2 * x + 1]);
                m = std::max(m, v[(size_t)c * h * w + (size_t)(2 * y + 1) * w + 2 * x]);
                m = std::max(m, v[(size_t)c * h * w + (size_t)(2 * y + 1) * w + 2 * x + 1]);
                o[(size_t)c * oh * ow + (size_t)y * ow + x] = m;
            }
    v.swap(o);
}

}  // namespace

bool Cnn::read_tensor(const std::vector<uint8_t>& buf, size_t& off, std::string name,
                      std::vector<float>& out, int expect_ndims, std::initializer_list<int> dims) {
    char nm[16];
    if (off + 16 > buf.size()) return false;
    std::memcpy(nm, buf.data() + off, 16);
    off += 16;
    if (std::string(nm) != name) return false;
    int nd = rd<int32_t>(buf, off);
    off += 4;
    if (nd != expect_ndims) return false;
    size_t total = 1;
    int i = 0;
    for (int d : dims) {
        int64_t v = rd<int64_t>(buf, off);
        off += 8;
        if (v != d) return false;
        total *= (size_t)v;
        ++i;
    }
    (void)i;
    if (off + total * 4 > buf.size()) return false;
    out.resize(total);
    std::memcpy(out.data(), buf.data() + off, total * 4);
    off += total * 4;
    return true;
}

bool Cnn::load(const std::string& path, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        loaded_ = false;
        return false;
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open weights: " + path);
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)std::max(0L, n));
    if (n > 0 && std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); return fail("short read: " + path); }
    std::fclose(f);
    if (buf.size() < 20 || std::memcmp(buf.data(), "CVLMCNN1", 8) != 0) return fail("bad weights header");
    size_t off = 8;
    size_ = rd<int32_t>(buf, off); off += 4;
    int nt = rd<int32_t>(buf, off); off += 4;
    bool ok = size_ > 0 && read_tensor(buf, off, "W1", W1, 4, {12, 3, 3, 3}) && read_tensor(buf, off, "b1", b1, 1, {12}) &&
              read_tensor(buf, off, "W2", W2, 4, {24, 12, 3, 3}) && read_tensor(buf, off, "b2", b2, 1, {24}) &&
              read_tensor(buf, off, "W3", W3, 2, {864, 64}) && read_tensor(buf, off, "b3", b3, 1, {64}) &&
              read_tensor(buf, off, "W4", W4, 2, {64, 13}) && read_tensor(buf, off, "b4", b4, 1, {13});
    has_hl_ = ok && nt >= 10 && read_tensor(buf, off, "W4h", W4h, 2, {64, 1}) && read_tensor(buf, off, "b4h", b4h, 1, {1});
    if (!ok) return fail("unexpected tensor layout in " + path);
    loaded_ = true;
    return true;
}

void Cnn::forward(const uint8_t* cells, int count, std::vector<float>& logits,
                  std::vector<float>* highlight) const {
    const int S = size_;
    logits.assign((size_t)count * 13, 0.0f);
    if (highlight) highlight->assign(count, 0.0f);
    if (!loaded_) return;
    // input plane: 3 x S x S
    std::vector<float> x((size_t)3 * S * S);
    std::vector<float> h1, h2;
    for (int n = 0; n < count; ++n) {
        const uint8_t* c = cells + (size_t)n * S * S * 3;
        for (int y = 0; y < S; ++y)
            for (int xx = 0; xx < S; ++xx)
                for (int ch = 0; ch < 3; ++ch)
                    x[(size_t)ch * S * S + y * S + xx] = c[(y * S + xx) * 3 + ch] / 127.5f - 1.0f;
        conv3x3(x.data(), 3, S, S, W1.data(), b1.data(), 12, h1);
        relu(h1);
        int o1h, o1w;
        maxpool2(h1, 12, S, S, o1h, o1w);
        conv3x3(h1.data(), 12, o1h, o1w, W2.data(), b2.data(), 24, h2);
        relu(h2);
        int o2h, o2w;
        maxpool2(h2, 24, o1h, o1w, o2h, o2w);          // 24 x 6 x 6
        // fc1: 864 -> 64
        std::vector<float> fc(64);
        for (int o = 0; o < 64; ++o) {
            float acc = b3[o];
            for (int k = 0; k < 864; ++k) acc += h2[(size_t)k] * W3[(size_t)k * 64 + o];
            fc[o] = acc > 0 ? acc : 0;
        }
        for (int o = 0; o < 13; ++o) {
            float acc = b4[o];
            for (int k = 0; k < 64; ++k) acc += fc[k] * W4[(size_t)k * 13 + o];
            logits[(size_t)n * 13 + o] = acc;
        }
        if (highlight && has_hl_) {
            float acc = b4h[0];
            for (int k = 0; k < 64; ++k) acc += fc[k] * W4h[k];
            (*highlight)[n] = acc;
        }
    }
}

}  // namespace vision
