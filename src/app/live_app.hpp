// live_app.hpp — the overlay process: screen -> board -> Stockfish -> blue arrows + eval bar.
#pragma once

#include "platform/win_util.hpp"

namespace app {

// Runs until the quit hotkey. Returns the process exit code.
int run_live(HINSTANCE inst);

// "--check-update": prints whether a newer release exists on GitHub.
int check_update_cli();

}  // namespace app
