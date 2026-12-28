// strings.hpp — every user-visible string of the app, English only (since v4.0).
#pragma once

namespace str {

inline constexpr const char* kAppTitle = "ChessVLM";
inline constexpr const char* kLauncherTitle = "NURSULTAN CLIENT";
inline constexpr const char* kLaunch = "LAUNCH";
inline constexpr const char* kStop = "STOP";
inline constexpr const char* kCheckForUpdates = "CHECK FOR UPDATES";
inline constexpr const char* kInstallUpdate = "INSTALL UPDATE";
inline constexpr const char* kUpToDate = "You have the latest version";
inline constexpr const char* kUpdateAvailable = "Update available: ";
inline constexpr const char* kDownloading = "Downloading...";
inline constexpr const char* kInstalling = "Installing...";
inline constexpr const char* kUpdateFailed = "Update failed";

inline constexpr const char* kTabHome = "HOME";
inline constexpr const char* kTabEngine = "ENGINE";
inline constexpr const char* kTabHotkeys = "HOTKEYS";
inline constexpr const char* kTabUpdates = "UPDATES";
inline constexpr const char* kTabSettings = "SETTINGS";

inline constexpr const char* kHkToggleOverlay = "Toggle overlay";
inline constexpr const char* kHkToggleArrows = "Toggle best-move arrows";
inline constexpr const char* kHkToggleBar = "Toggle evaluation bar";
inline constexpr const char* kHkSelectBoard = "Select board area";
inline constexpr const char* kHkReanalyze = "Re-analyze now";
inline constexpr const char* kHkQuit = "Quit";

inline constexpr const char* kEnginePath = "Stockfish path";
inline constexpr const char* kThreads = "Threads";
inline constexpr const char* kHash = "Hash (MB)";
inline constexpr const char* kMultiPv = "MultiPV lines";
inline constexpr const char* kDepth = "Depth limit (0 = auto)";
inline constexpr const char* kMoveTime = "Move time (ms)";
inline constexpr const char* kSkill = "Skill level (0-20)";
inline constexpr const char* kSave = "SAVE";
inline constexpr const char* kQuitApp = "QUIT";

inline constexpr const char* kBoardNotFound = "Board not found on screen";
inline constexpr const char* kSelectPrompt = "Drag a rectangle over the chess board";
inline constexpr const char* kBarSiteDetected = "Site eval bar detected - own bar hidden";

}  // namespace str
