// http.hpp — WinHTTP GET (string or file with progress).
#pragma once

#include <functional>
#include <string>

namespace http {

// GET a small text resource (GitHub API). Adds User-Agent + Accept headers.
bool get_string(const std::string& url, std::string& out, std::string* err = nullptr);

// Downloads to `dest` (overwrites); progress(done, total) may be called from this thread.
bool download_file(const std::string& url, const std::string& dest,
                   const std::function<void(long long, long long)>& progress, std::string* err = nullptr);

}  // namespace http
