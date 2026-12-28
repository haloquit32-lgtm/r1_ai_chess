#include "live_app.hpp"

#include <cstdio>
#include <string>
#include <vector>

#include "core/boardfind.hpp"
#include "core/boardreader.hpp"
#include "core/config.hpp"
#include "core/pipeline.hpp"
#include "core/strings.hpp"
#include "core/version.hpp"
#include "platform/engine_proc.hpp"
#include "platform/hotkeys.hpp"
#include "platform/http.hpp"
#include "platform/overlay_window.hpp"
#include "platform/screen_capture.hpp"
#include "platform/select_region.hpp"

namespace app {

namespace {

std::string data_dir() { return win::exe_dir() + "\\data"; }

void print_status(const app::OverlayState& st, const std::string& fen) {
    std::printf("[r1chess AI] %s\n", st.label.c_str());
    if (!fen.empty()) std::printf("           fen: %s\n", fen.c_str());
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
    std::printf("Hotkeys: %s overlay, %s arrows, %s bar, %s board area, %s reanalyze, %s quit\n",
                settings.hotkeys.toggle_overlay.c_str(), settings.hotkeys.toggle_arrows.c_str(),
                settings.hotkeys.toggle_bar.c_str(), settings.hotkeys.select_board.c_str(),
                settings.hotkeys.reanalyze.c_str(), settings.hotkeys.quit_app.c_str());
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
    bool manual_bbox = settings.bbox[2] > settings.bbox[0] && settings.bbox[3] > settings.bbox[1];
    if (manual_bbox) {
        pipe.set_quad({geom::Pt((float)settings.bbox[0], (float)settings.bbox[1]),
                       geom::Pt((float)settings.bbox[2], (float)settings.bbox[1]),
                       geom::Pt((float)settings.bbox[2], (float)settings.bbox[3]),
                       geom::Pt((float)settings.bbox[0], (float)settings.bbox[3])});
    }

    HWND h = overlay.hwnd();
    win::register_hotkey(h, win::Hotkeys::kToggleOverlay, settings.hotkeys.toggle_overlay);
    win::register_hotkey(h, win::Hotkeys::kToggleArrows, settings.hotkeys.toggle_arrows);
    win::register_hotkey(h, win::Hotkeys::kToggleBar, settings.hotkeys.toggle_bar);
    win::register_hotkey(h, win::Hotkeys::kSelectBoard, settings.hotkeys.select_board);
    win::register_hotkey(h, win::Hotkeys::kReanalyze, settings.hotkeys.reanalyze);
    win::register_hotkey(h, win::Hotkeys::kQuit, settings.hotkeys.quit_app);

    bool running = true;
    DWORD last_detect = 0, last_read = 0, last_print = 0;
    std::string last_fen, last_label;
    bool printed_empty = false;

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
                    if (sf.running() && pipe.has_quad()) sf.set_position(pipe.position_fen());
                } else if (id == win::Hotkeys::kSelectBoard) {
                    win::RegionResult rr = win::select_region(inst, vs.x, vs.y, vs.w, vs.h);
                    if (rr.ok) {
                        settings.bbox[0] = rr.rect.left - vs.x;
                        settings.bbox[1] = rr.rect.top - vs.y;
                        settings.bbox[2] = rr.rect.right - vs.x;
                        settings.bbox[3] = rr.rect.bottom - vs.y;
                        cfg::save(win::config_path(), settings);
                        pipe.set_quad({geom::Pt((float)settings.bbox[0], (float)settings.bbox[1]),
                                       geom::Pt((float)settings.bbox[2], (float)settings.bbox[1]),
                                       geom::Pt((float)settings.bbox[2], (float)settings.bbox[3]),
                                       geom::Pt((float)settings.bbox[0], (float)settings.bbox[3])});
                        std::printf("[r1chess AI] board area: %d,%d - %d,%d\n", settings.bbox[0], settings.bbox[1],
                                    settings.bbox[2], settings.bbox[3]);
                    }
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

        DWORD now = GetTickCount();
        img::Image frame = cap.grab();     // full virtual screen; frame coords == vs coords

        if (now - last_detect > 1500) {
            last_detect = now;
            if (!pipe.has_quad()) {
                int bbox[4] = {settings.bbox[0], settings.bbox[1], settings.bbox[2], settings.bbox[3]};
                bool ok = pipe.detect(frame, manual_bbox ? bbox : nullptr);
                if (ok) {
                    const auto& q = pipe.quad();
                    std::printf("[r1chess AI] board found: (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f)\n", q[0].x,
                                q[0].y, q[1].x, q[1].y, q[2].x, q[2].y, q[3].x, q[3].y);
                    std::fflush(stdout);
                } else if (!printed_empty) {
                    printed_empty = true;
                    std::printf("[r1chess AI] %s - waiting...\n", str::kBoardNotFound);
                    std::fflush(stdout);
                }
            }
        }

        if (now - last_read > 250 && pipe.has_quad()) {
            last_read = now;
            img::Image warped = vision::warp_board(frame, pipe.quad());
            if (geom::checkerboard_score(warped) < 0.70f) {
                pipe.clear_quad();
            } else {
                vision::BoardRead br = reader.read(warped);
                std::string fen = br.placement + " " + (br.turn == "b" ? "b" : "w") + " - - 0 1";
                if (fen != last_fen || pipe.placement() != br.placement) {
                    pipe.on_board(br);
                    last_fen = fen;
                    if (sf.running()) sf.set_position(pipe.position_fen());
                    std::printf("[r1chess AI] position: %s\n", fen.c_str());
                    std::fflush(stdout);
                }
            }
        }

        std::vector<uci::Info> lines = sf.snapshot();
        OverlayState st = pipe.build(frame, lines);
        overlay.render(st, vs.x, vs.y);

        if (now - last_print > 1000 && st.has_board) {
            last_print = now;
            if (st.label != last_label) {
                last_label = st.label;
                print_status(st, "");
            }
        }
        Sleep(30);
    }

    win::unregister_hotkeys(h);
    sf.quit();
    overlay.destroy();
    std::printf("[r1chess AI] bye\n");
    return 0;
}

int check_update_cli() {
    std::string body, err;
    std::string url = std::string("https://api.github.com/repos/") + kRepo + "/releases/latest";
    if (!http::get_string(url, body, &err)) {
        std::printf("update check failed: %s\n", err.c_str());
        return 1;
    }
    Release rel;
    if (!parse_release_json(body, "ChessVLM-win64.zip", rel)) {
        std::printf("no release asset found\n");
        return 1;
    }
    if (is_newer(rel.version, kAppVersion)) {
        std::printf("update available: v%s (current v%s)\n", rel.version.c_str(), kAppVersion);
        return 0;
    }
    std::printf("up to date: v%s (latest v%s)\n", kAppVersion, rel.version.c_str());
    return 0;
}

}  // namespace app
