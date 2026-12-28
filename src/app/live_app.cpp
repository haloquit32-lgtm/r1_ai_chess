// live_app.cpp — the overlay loop, following v3.6 live.py:
//   grab -> board finds itself (find_board) -> board_changed -> wait settle / mouse drag ->
//   fast move detection (detect_simple_move) or CNN read -> BoardTracker -> Stockfish ->
//   blue arrows + eval bar. No manual board area: the board is detected automatically and
//   re-detected whenever the window moves.
#include "live_app.hpp"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/boardfind.hpp"
#include "core/boardreader.hpp"
#include "core/config.hpp"
#include "core/pipeline.hpp"
#include "core/strings.hpp"
#include "core/tracker.hpp"
#include "core/version.hpp"
#include "platform/engine_proc.hpp"
#include "platform/hotkeys.hpp"
#include "platform/http.hpp"
#include "platform/overlay_window.hpp"
#include "platform/screen_capture.hpp"

namespace app {

namespace {

std::string data_dir() { return win::exe_dir() + "\\data"; }

// v3.6 defaults: settle_ms = 50 (a change must stay this long on screen), cnn_check_ms = 400
constexpr DWORD kSettleMs = 60;
constexpr DWORD kCnnCheckMs = 400;
constexpr DWORD kDetectRetryMs = 250;   // no board on screen: try again at most this often
constexpr float kMinConf = 0.60f;       // below this the CNN reading is not trusted (v3.6)

bool mouse_held() { return (GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0; }

using Cell = std::pair<int, int>;

bool subset(const std::vector<Cell>& a, const std::vector<Cell>& b) {
    for (const Cell& c : a)
        if (std::find(b.begin(), b.end(), c) == b.end()) return false;
    return true;
}

std::vector<Cell> sym_diff(const std::vector<Cell>& a, const std::vector<Cell>& b) {
    std::vector<Cell> out;
    for (const Cell& c : a)
        if (std::find(b.begin(), b.end(), c) == b.end()) out.push_back(c);
    for (const Cell& c : b)
        if (std::find(a.begin(), a.end(), c) == a.end()) out.push_back(c);
    return out;
}

void print_status(const OverlayState& st) {
    std::printf("[r1chess AI] %s\n", st.label.c_str());
    if (!st.fen.empty()) std::printf("           fen: %s\n", st.fen.c_str());
    for (size_t i = 0; i < st.arrows.size(); ++i)
        std::printf("           arrow %d: %s\n", (int)i + 1, st.arrows[i].uci.c_str());
    if (st.bar.valid && !st.site_bar) std::printf("           eval: %s\n", st.bar.label.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_live(HINSTANCE inst) {
    cfg::Settings settings = cfg::load(win::config_path());
    if (settings.engine.path.empty()) settings.engine.path = win::find_stockfish();
    std::printf("%s %s - live overlay (r1chess AI)\n", str::kAppTitle, kAppVersion);
    std::printf("The board is found automatically. Hotkeys: %s overlay, %s arrows, %s bar, %s reanalyze, %s quit\n",
                settings.hotkeys.toggle_overlay.c_str(), settings.hotkeys.toggle_arrows.c_str(),
                settings.hotkeys.toggle_bar.c_str(), settings.hotkeys.reanalyze.c_str(),
                settings.hotkeys.quit_app.c_str());
    std::fflush(stdout);

    vision::BoardReader reader;
    std::string err;
    if (!reader.load(data_dir() + "\\cnn.bin", &err)) {
        std::printf("error: %s\n", err.c_str());
        return 2;
    }

    win::OverlayWindow overlay;
    if (!overlay.create(inst)) {
        std::printf("error: cannot create the overlay window\n");
        return 2;
    }
    win::ScreenCapture cap;
    win::ScreenRect vs = win::ScreenCapture::virtual_screen();

    engine::Stockfish sf;
    if (!settings.engine.path.empty() && sf.start(settings.engine.path, &err)) {
        sf.set_options(settings.engine);
    } else {
        std::printf("warning: engine not started (%s); arrows need Stockfish\n", err.c_str());
    }

    Pipeline pipe;
    pipe.show_arrows = settings.show_arrows;
    pipe.show_bar = settings.show_bar;
    pipe.check_game = settings.game_check;

    HWND h = overlay.hwnd();
    win::register_hotkey(h, win::Hotkeys::kToggleOverlay, settings.hotkeys.toggle_overlay);
    win::register_hotkey(h, win::Hotkeys::kToggleArrows, settings.hotkeys.toggle_arrows);
    win::register_hotkey(h, win::Hotkeys::kToggleBar, settings.hotkeys.toggle_bar);
    win::register_hotkey(h, win::Hotkeys::kReanalyze, settings.hotkeys.reanalyze);
    win::register_hotkey(h, win::Hotkeys::kQuit, settings.hotkeys.quit_app);

    bool running = true;
    img::Image last_warp;            // board picture the game state is in sync with
    bool have_last = false;
    img::Image settle_warp;          // picture seen at settle_at
    bool have_settle = false;
    DWORD settle_at = 0;
    DWORD last_cnn_check = 0, last_detect = 0, last_print = 0;
    int geom_tick = 0;
    bool said_not_found = false;
    std::string last_label, last_fen;

    // Read the board with the CNN and sync the tracked game (v3.6 _cnn_sync).
    // Returns handled = the CNN could read the board (no full restart needed);
    // *moved = the tracked position really changed (not just a highlight / dots change).
    auto cnn_sync = [&](const img::Image& warp, bool* moved) -> bool {
        if (moved) *moved = false;
        vision::BoardRead br = reader.read(warp);
        if (br.conf < kMinConf) return false;
        std::string before = pipe.position_fen();
        std::string st = pipe.on_board(br, br.turn_known, br.last_move);
        std::string after = pipe.position_fen();
        if (st.rfind("invalid", 0) == 0) {
            std::printf("[r1chess AI] %s\n", st.c_str());
            std::fflush(stdout);
            return false;
        }
        if (!after.empty() && after != before) {
            std::printf("[r1chess AI] %s: %s\n", st.c_str(), after.c_str());
            std::fflush(stdout);
            if (sf.running()) sf.set_position(after);
            if (moved) *moved = true;
        }
        return true;
    };

    while (running) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_HOTKEY) {
                int id = (int)msg.wParam;
                if (id == win::Hotkeys::kToggleOverlay) {
                    pipe.show_overlay = !pipe.show_overlay;
                    std::printf("[r1chess AI] overlay %s\n", pipe.show_overlay ? "on" : "off");
                } else if (id == win::Hotkeys::kToggleArrows) {
                    pipe.show_arrows = !pipe.show_arrows;
                    std::printf("[r1chess AI] arrows %s\n", pipe.show_arrows ? "on" : "off");
                } else if (id == win::Hotkeys::kToggleBar) {
                    pipe.show_bar = !pipe.show_bar;
                    std::printf("[r1chess AI] eval bar %s\n", pipe.show_bar ? "on" : "off");
                } else if (id == win::Hotkeys::kReanalyze) {
                    if (sf.running() && pipe.has_board()) sf.set_position(pipe.position_fen());
                } else if (id == win::Hotkeys::kQuit) {
                    running = false;
                }
                std::fflush(stdout);
                continue;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!running) break;

        img::Image frame = cap.grab();
        if (frame.empty()) {
            Sleep(20);
            continue;
        }
        DWORD now = GetTickCount();

        // ---- 1. board geometry: the board finds itself (v3.6 step)
        img::Image warp;
        bool have_warp = false;
        if (pipe.has_quad()) {
            warp = vision::warp_board(frame, pipe.quad());
            have_warp = true;
            // the checkerboard test every 2nd frame: a moved window is noticed within ~40 ms
            if ((++geom_tick % 2) == 0 && geom::checkerboard_score(warp) < vision::kMinBoardScore) {
                pipe.clear_quad();          // window moved / board resized -> re-detect
                have_warp = false;
                have_last = false;
            }
        }
        if (!have_warp) {
            if (now - last_detect < kDetectRetryMs) {
                Sleep(20);
                continue;
            }
            last_detect = now;
            vision::BoardDetect det = vision::find_board(frame);
            if (det.score < vision::kMinBoardScore) {
                pipe.clear_quad();
                if (!said_not_found) {
                    said_not_found = true;
                    std::printf("[r1chess AI] board not found (score %.2f) - the window must not cover "
                                "the board, waiting...\n",
                                det.score);
                    std::fflush(stdout);
                }
                Sleep(20);
                continue;
            }
            said_not_found = false;
            pipe.set_quad(det.quad);
            warp = vision::warp_board(frame, det.quad);
            have_warp = true;
            geom_tick = 0;
            std::printf("[r1chess AI] board found: (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f)\n",
                        det.quad[0].x, det.quad[0].y, det.quad[1].x, det.quad[1].y, det.quad[2].x,
                        det.quad[2].y, det.quad[3].x, det.quad[3].y);
            std::fflush(stdout);
        }

        // ---- 2. did the picture change?
        bool changed = !have_last || vision::board_changed(last_warp, warp);
        if (changed) {
            // v3.6 _wait_settle: a change must last settle_ms on screen; while the left mouse
            // button is held a piece is being dragged and the frame is not a move yet
            bool settling = false;
            if (have_last) {
                if (mouse_held() || !have_settle || vision::any_cell_changed(settle_warp, warp)) {
                    // a piece is being dragged, or the picture is still changing: restart the timer
                    settle_warp = warp;
                    have_settle = true;
                    settle_at = now;
                    settling = true;
                } else {
                    settling = (now - settle_at) < kSettleMs;
                }
            }
            if (!settling) {
                std::optional<chess::Move> mv;
                bool side_fixed = false;
                bool handled = false, moved = false;
                std::vector<Cell> noise;
                if (have_last && pipe.has_board()) {
                    // the highlight squares change on every move without a piece moving there
                    auto hl_prev = vision::BoardReader::highlight_squares(last_warp);
                    auto hl_cur = vision::BoardReader::highlight_squares(warp);
                    noise = sym_diff(hl_prev, hl_cur);
                    mv = detect_simple_move(pipe.board(), last_warp, warp, pipe.flipped(), noise);
                    if (mv && hl_cur.size() == 2 &&
                        !subset(move_cells(pipe.board(), *mv, pipe.flipped()), hl_cur))
                        mv.reset();                 // a frame was missed: let the CNN restore it
                    if (!mv) {
                        chess::Board alt = pipe.board();
                        alt.turn ^= 1;
                        if (alt.position_ok()) {
                            auto m2 = detect_simple_move(alt, last_warp, warp, pipe.flipped(), noise);
                            if (m2) {
                                bool ok = hl_cur.size() != 2 ||
                                          subset(move_cells(alt, *m2, pipe.flipped()), hl_cur);
                                if (ok) {
                                    mv = m2;
                                    side_fixed = true;
                                }
                            }
                        }
                    }
                }
                if (mv && !noise.empty()) {
                    // the highlight squares changed too: a pixel diff cannot tell a real move
                    // from a highlight-only change -> let the CNN read the pieces (v3.6 step)
                    handled = cnn_sync(warp, &moved);
                    if (handled) mv.reset();
                }
                if (mv) {
                    if (side_fixed) pipe.flip_turn();      // accept the corrected side to move
                    std::string st = pipe.on_move(*mv);
                    std::printf("[r1chess AI] %s %s (local): %s\n", st.c_str(),
                                pipe.board().move_uci(*mv).c_str(), pipe.position_fen().c_str());
                    std::fflush(stdout);
                    if (sf.running()) sf.set_position(pipe.position_fen());
                } else if (!handled) {
                    cnn_sync(warp, &moved);
                }
                last_warp = warp;
                have_last = true;
                settle_warp = warp;
                have_settle = true;
                settle_at = now;
            }
        } else if (pipe.has_board() && now - last_cnn_check >= kCnnCheckMs) {
            // pixels say "nothing changed" - still ask the CNN now and then: a tiny change
            // (a highlight moved, a piece slipped under the threshold) must not freeze the board
            last_cnn_check = now;
            bool moved = false;
            cnn_sync(warp, &moved);
        }

        // ---- 3. draw
        std::vector<uci::Info> lines = sf.snapshot();
        OverlayState st = pipe.build(frame, lines);
        overlay.render(st, vs.x, vs.y);

        if (now - last_print > 1000 && st.has_board) {
            last_print = now;
            if (st.label != last_label || st.fen != last_fen) {
                last_label = st.label;
                last_fen = st.fen;
                print_status(st);
            }
        }
        Sleep(20);
    }

    win::unregister_hotkeys(h);
    sf.quit();
    overlay.destroy();
    std::printf("[r1chess AI] bye\n");
    return 0;
}

int check_update_cli() {
    // version.txt from the main branch: no GitHub API, so no 403 rate limit
    std::string body, err, ver;
    std::string url = std::string("https://raw.githubusercontent.com/") + kRepo + "/main/version.txt";
    if (!http::get_string(url, body, &err) || !parse_version_txt(body, ver)) {
        std::printf("update check failed: %s\n", err.empty() ? "bad version.txt" : err.c_str());
        return 1;
    }
    if (is_newer(ver, kAppVersion)) {
        std::printf("update available: v%s (current v%s)\n", ver.c_str(), kAppVersion);
        return 0;
    }
    std::printf("up to date: v%s (latest v%s)\n", kAppVersion, ver.c_str());
    return 0;
}

}  // namespace app
