#include "http.hpp"

#include "win_util.hpp"

#include <winhttp.h>

#include <cstdio>
#include <vector>

namespace http {

namespace {

struct Handle {
    HINTERNET h = nullptr;
    ~Handle() { if (h) WinHttpCloseHandle(h); }
};

bool parse_url(const std::string& url, bool& secure, std::wstring& host, std::wstring& path) {
    std::wstring w = win::widen(url);
    size_t p = w.find(L"://");
    if (p == std::wstring::npos) return false;
    std::wstring scheme = w.substr(0, p);
    secure = (scheme == L"https");
    size_t start = p + 3;
    size_t slash = w.find(L'/', start);
    host = w.substr(start, slash == std::wstring::npos ? std::wstring::npos : slash - start);
    path = slash == std::wstring::npos ? L"/" : w.substr(slash);
    return !host.empty();
}

HINTERNET open_request(const std::string& url, std::string* err, bool& secure) {
    std::wstring host, path;
    if (!parse_url(url, secure, host, path)) {
        if (err) *err = "bad url";
        return nullptr;
    }
    Handle session, connect, request;
    session.h = WinHttpOpen(L"r1chess-AI/4.1", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                            WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session.h) {
        if (err) *err = "WinHttpOpen failed";
        return nullptr;
    }
    connect.h = WinHttpConnect(session.h, host.c_str(), secure ? INTERNET_DEFAULT_HTTPS_PORT : INTERNET_DEFAULT_HTTP_PORT, 0);
    if (!connect.h) {
        if (err) *err = "WinHttpConnect failed";
        return nullptr;
    }
    request.h = WinHttpOpenRequest(connect.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                   WINHTTP_DEFAULT_ACCEPT_TYPES, secure ? WINHTTP_FLAG_SECURE : 0);
    if (!request.h) {
        if (err) *err = "WinHttpOpenRequest failed";
        return nullptr;
    }
    WinHttpAddRequestHeaders(request.h, L"User-Agent: r1chess-AI-Updater\r\nAccept: application/json, */*\r\n",
                             (ULONG)-1L, WINHTTP_ADDREQ_FLAG_ADD);
    if (!WinHttpSendRequest(request.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(request.h, nullptr)) {
        if (err) *err = "request failed (" + std::to_string(GetLastError()) + ")";
        return nullptr;
    }
    DWORD status = 0, len = sizeof(status);
    WinHttpQueryHeaders(request.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                        &status, &len, WINHTTP_NO_HEADER_INDEX);
    if (status != 200) {
        if (err) *err = "HTTP " + std::to_string(status);
        return nullptr;
    }
    HINTERNET ret = request.h;
    request.h = nullptr;
    // session and connect are closed by their destructors; WinHTTP keeps them alive while
    // the request handle is open (reference counted).
    return ret;
}

}  // namespace

bool get_string(const std::string& url, std::string& out, std::string* err) {
    out.clear();
    bool secure = false;
    HINTERNET req = open_request(url, err, secure);
    if (!req) return false;
    Handle r;
    r.h = req;
    std::vector<char> buf(16384);
    DWORD got = 0;
    while (WinHttpReadData(r.h, buf.data(), (DWORD)buf.size(), &got) && got > 0)
        out.append(buf.data(), got);
    return !out.empty();
}

bool download_file(const std::string& url, const std::string& dest,
                   const std::function<void(long long, long long)>& progress, std::string* err) {
    bool secure = false;
    HINTERNET req = open_request(url, err, secure);
    if (!req) return false;
    Handle r;
    r.h = req;
    long long total = 0;
    {
        wchar_t lenbuf[64];
        DWORD len = sizeof(lenbuf);
        if (WinHttpQueryHeaders(r.h, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, lenbuf, &len,
                                WINHTTP_NO_HEADER_INDEX))
            total = _wtoi64(lenbuf);
    }
    FILE* f = _wfopen(win::widen(dest).c_str(), L"wb");
    if (!f) {
        if (err) *err = "cannot create " + dest;
        return false;
    }
    std::vector<char> buf(65536);
    DWORD got = 0;
    long long done = 0;
    bool ok = true;
    while (WinHttpReadData(r.h, buf.data(), (DWORD)buf.size(), &got) && got > 0) {
        if (fwrite(buf.data(), 1, got, f) != got) { ok = false; break; }
        done += got;
        if (progress) progress(done, total);
    }
    fclose(f);
    if (!ok && err) *err = "write failed";
    return ok;
}

}  // namespace http
