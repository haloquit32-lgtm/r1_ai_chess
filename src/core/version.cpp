#include "version.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <vector>

#include "json.hpp"

// NOTE: sha256 in this file is a small portable implementation (platform layer may use CNG
// instead); the updater only needs it to verify the downloaded asset.

namespace app {

bool parse_version(const std::string& text, std::vector<int>& out) {
    out.clear();
    std::string t = text;
    while (!t.empty() && (t[0] == 'v' || t[0] == 'V' || t[0] == ' ')) t.erase(t.begin());
    if (t.empty()) return false;
    size_t i = 0;
    while (i < t.size()) {
        if (!std::isdigit((unsigned char)t[i])) return false;
        int v = 0;
        while (i < t.size() && std::isdigit((unsigned char)t[i])) { v = v * 10 + (t[i] - '0'); ++i; }
        out.push_back(v);
        if (i < t.size()) {
            if (t[i] != '.') return false;
            ++i;
            if (i >= t.size()) return false;
        }
    }
    return !out.empty();
}

bool is_newer(const std::string& latest, const std::string& current) {
    std::vector<int> a, b;
    if (!parse_version(latest, a) || !parse_version(current, b)) return false;
    size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        int x = i < a.size() ? a[i] : 0;
        int y = i < b.size() ? b[i] : 0;
        if (x != y) return x > y;
    }
    return false;
}

namespace {
std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
}  // namespace

bool parse_release_json(const std::string& body, const std::string& preferred_asset, Release& out) {
    bool ok = false;
    json::Value v = json::Value::parse(body, &ok);
    if (!ok || !v.is_object()) return false;
    std::string tag = v.get_string("tag_name");
    std::vector<int> nums;
    if (!parse_version(tag, nums)) return false;
    out = Release{};
    out.tag = tag;
    out.version = tag;
    if (!out.version.empty() && (out.version[0] == 'v' || out.version[0] == 'V')) out.version.erase(0, 1);
    const json::Value* assets = v.get("assets");
    if (!assets || !assets->is_array()) return false;
    const json::Value* pick = nullptr;
    for (const json::Value& a : assets->array())
        if (lower(a.get_string("name")) == lower(preferred_asset)) { pick = &a; break; }
    if (!pick && !preferred_asset.empty()) {
        // fallback: same extension, name contains the preferred stem
        std::string ext = preferred_asset.substr(preferred_asset.find_last_of('.'));
        for (const json::Value& a : assets->array()) {
            std::string n = lower(a.get_string("name"));
            if (n.size() > ext.size() && n.compare(n.size() - ext.size(), ext.size(), lower(ext)) == 0 &&
                n.find("chessvlm") != std::string::npos) { pick = &a; break; }
        }
    }
    if (!pick) return false;
    out.asset_name = pick->get_string("name");
    out.asset_url = pick->get_string("browser_download_url");
    out.size = pick->get_int("size", 0);
    std::string digest = lower(pick->get_string("digest"));
    if (digest.rfind("sha256:", 0) == 0) out.sha256 = digest.substr(7);
    if (out.sha256.empty()) {
        for (const json::Value& a : assets->array())
            if (a.get_string("name") == out.asset_name + ".sha256")
                out.sha256 = "need:" + a.get_string("browser_download_url");
    }
    return !out.asset_url.empty();
}


bool parse_installer_asset(const std::string& body, const std::string& version, Release& out) {
    bool ok = false;
    json::Value v = json::Value::parse(body, &ok);
    if (!ok || !v.is_object()) return false;
    const json::Value* assets = v.get("assets");
    if (!assets || !assets->is_array()) return false;
    out = Release{};
    out.version = version;
    out.tag = v.get_string("tag_name");
    const json::Value* pick = nullptr;
    std::string want = lower("ChessVLM-setup-" + version + ".exe");
    for (const json::Value& a : assets->array())
        if (lower(a.get_string("name")) == want) { pick = &a; break; }
    if (!pick) {
        for (const json::Value& a : assets->array()) {
            std::string n = lower(a.get_string("name"));
            if (n.rfind("chessvlm-setup-", 0) == 0 && n.size() > 4 && n.compare(n.size() - 4, 4, ".exe") == 0) {
                pick = &a;
                break;
            }
        }
    }
    if (!pick) return false;
    out.asset_name = pick->get_string("name");
    out.asset_url = pick->get_string("browser_download_url");
    out.size = pick->get_int("size", 0);
    std::string digest = lower(pick->get_string("digest"));
    if (digest.rfind("sha256:", 0) == 0) out.sha256 = digest.substr(7);
    if (out.sha256.empty()) {
        for (const json::Value& a : assets->array())
            if (a.get_string("name") == out.asset_name + ".sha256")
                out.sha256 = "need:" + a.get_string("browser_download_url");
    }
    return !out.asset_url.empty();
}

bool parse_release_tag(const std::string& body, std::string& version) {
    bool ok = false;
    json::Value v = json::Value::parse(body, &ok);
    if (!ok || !v.is_object()) return false;
    std::string tag = v.get_string("tag_name");
    std::vector<int> nums;
    if (!parse_version(tag, nums)) return false;
    version = tag;
    if (!version.empty() && (version[0] == 'v' || version[0] == 'V')) version.erase(0, 1);
    return true;
}

// ---------------------------------------------------------------------------- sha256
namespace {
const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

struct Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64]{};
    size_t buf_len = 0;
    uint64_t total = 0;

    void block(const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t)p[i * 4] << 24 | (uint32_t)p[i * 4 + 1] << 16 | (uint32_t)p[i * 4 + 2] << 8 | p[i * 4 + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = (const uint8_t*)data;
        total += len;
        while (len) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take; p += take; len -= take;
            if (buf_len == 64) { block(buf); buf_len = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(lenb, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
        return std::string(out, 64);
    }
};
}  // namespace

bool parse_version_txt(const std::string& body, std::string& version) {
    std::string t;
    for (char c : body) {
        if (std::isspace((unsigned char)c)) { if (!t.empty()) break; }
        else t += c;
    }
    std::vector<int> nums;
    if (t.empty() || !parse_version(t, nums)) return false;
    version = t;
    return true;
}

Release release_for_version(const std::string& version) {
    Release r;
    r.version = version;
    r.tag = "v" + version;
    std::string base = std::string("https://github.com/") + kRepo + "/releases/download/" + r.tag + "/";
    r.asset_name = "ChessVLM-setup-" + version + ".exe";
    r.asset_url = base + r.asset_name;
    r.sha256 = "need:" + r.asset_url + ".sha256";
    return r;
}

std::string sha256_hex(const void* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.hex();
}

bool sha256_file(const std::string& path, std::string& hex_out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    Sha256 s;
    uint8_t buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.update(buf, n);
    std::fclose(f);
    hex_out = s.hex();
    return true;
}

}  // namespace app
