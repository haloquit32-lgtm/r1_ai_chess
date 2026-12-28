// version.hpp — app version, semantic-ish compare, GitHub release parsing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace app {

inline constexpr const char* kAppVersion = "4.3";
inline constexpr const char* kAppName = "r1chess AI";
inline constexpr const char* kLauncherName = "r1chess AI";
inline constexpr const char* kRepo = "haloquit32-lgtm/r1_ai_chess";
inline constexpr const char* kUserAgent = "r1chess-AI-Updater";

// "v3.10" / "3.10" -> {3, 10}; false if not a version.
bool parse_version(const std::string& text, std::vector<int>& out);
// true when `latest` is greater than `current`
bool is_newer(const std::string& latest, const std::string& current);

struct Release {
    std::string version;        // "4.1"
    std::string tag;            // "v4.1"
    std::string asset_name;     // "ChessVLM-win64.zip" or installer
    std::string asset_url;
    std::string sha256;         // from asset digest or <asset>.sha256
    long long size = 0;
};

// Parses the GitHub `releases/latest` JSON. Returns false when the payload has no usable asset.
bool parse_release_json(const std::string& body, const std::string& preferred_asset, Release& out);
// Finds the Windows installer asset "ChessVLM-setup-<version>.exe" in the same JSON.
bool parse_installer_asset(const std::string& body, const std::string& version, Release& out);
// Tag + version only (no assets needed): false when the JSON has no tag.
bool parse_release_tag(const std::string& body, std::string& version);
// version.txt from the main branch ("4.2\n"): no GitHub API, so no 403 rate limit.
bool parse_version_txt(const std::string& body, std::string& version);
// Direct release asset URLs for a version (installer + its .sha256 on github.com).
Release release_for_version(const std::string& version);
std::string sha256_hex(const void* data, size_t len);
bool sha256_file(const std::string& path, std::string& hex_out);

}  // namespace app
