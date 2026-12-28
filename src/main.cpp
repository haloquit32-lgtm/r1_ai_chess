// main.cpp — chessvlm.exe entry point.
//   chessvlm.exe                 -> live overlay
//   chessvlm.exe --overlay       -> live overlay
//   chessvlm.exe --version       -> prints "r1chess AI 4.3"
//   chessvlm.exe --check-update  -> checks GitHub for a newer release
//   chessvlm.exe --init-config   -> writes the default settings file
#include <cstdio>
#include <cstring>
#include <string>

#include "app/live_app.hpp"
#include "core/config.hpp"
#include "core/version.hpp"
#include "platform/win_util.hpp"

#ifndef CHESSVLM_VERSION
#define CHESSVLM_VERSION "4.3"
#endif

int main(int argc, char** argv) {
    std::string cmd = argc > 1 ? argv[1] : "--overlay";
    if (cmd == "--version" || cmd == "-v") {
        std::printf("r1chess AI %s\n", CHESSVLM_VERSION);
        return 0;
    }
    if (cmd == "--help" || cmd == "-h") {
        std::printf("r1chess AI %s\n  --overlay      run the live overlay\n  --version      print the version\n"
                    "  --check-update check GitHub for a newer release\n  --init-config  write the default config\n",
                    CHESSVLM_VERSION);
        return 0;
    }
    if (cmd == "--check-update") return app::check_update_cli();
    if (cmd == "--init-config") {
        cfg::Settings s = cfg::defaults();
        s.engine.path = win::find_stockfish();
        cfg::save(win::config_path(), s);
        std::printf("config: %s\n", win::config_path().c_str());
        return 0;
    }
    HINSTANCE inst = GetModuleHandleW(nullptr);
    return app::run_live(inst);
}
