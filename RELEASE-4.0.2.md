# 4.0.2 | Windows validation candidate

Source only. The built-in stable updater is for the frozen Windows executable, not Python source. It checks at launch, then every six hours in the launcher or Tk session. Exit after the ready message to install. No health-based rollback after a failed application startup.

Windows acceptance checks before tagging:
- Build from the existing release workflow or build_exe.bat with Stockfish installed. Run chessvlm-live.exe. Verify Settings persistence, minimize, maximize and close on Windows 10/11.
- Start a local test board; check white/black scores and the marker after e4 and e5. Flip the board, move the window and repeat at 100%, 125% and 150% DPI. Verify no stale score on a new position. Analysis tab identification is heuristic.
- Tray > Restore Launcher twice should show one window. PLAY resumes the overlay, not autoplay. Closing the restored window leaves analysis paused. Use Resume overlay only to resume. Other preferences may require restart.
- Test a staged upgrade and failed swap in a disposable installation. Verify bad or missing checksums prevent staging. Test Windows tray Exit during and after download.

The old README's play-net-3 comparison used 4,000 positions, not 40,000. No shipped model weights changed in this revision.
