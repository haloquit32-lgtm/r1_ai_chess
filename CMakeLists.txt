cmake_minimum_required(VERSION 3.20)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/version.txt" CV_VERSION LIMIT_COUNT 1)
string(STRIP "${CV_VERSION}" CV_VERSION)
project(ChessVLM VERSION ${CV_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# put every configuration's exe into <build>/bin (build/bin/Release for the Visual Studio generator)
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/bin")
endforeach()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --------------------------------------------------------------------------- core (portable)
add_library(cvcore STATIC
    src/core/chess.cpp
    src/core/uci.cpp
    src/core/json.cpp
    src/core/version.cpp
    src/core/geom.cpp
    src/core/arrow.cpp
    src/core/evalbar.cpp
    src/core/cnn.cpp
    src/core/boardreader.cpp
    src/core/boardfind.cpp
    src/core/pipeline.cpp
    src/core/config.cpp
    src/core/engine_lines.cpp
)
target_include_directories(cvcore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
# windows.h defines min()/max() macros that break std::min/std::max on MSVC
target_compile_definitions(cvcore PUBLIC NOMINMAX)

# --------------------------------------------------------------------------- tests (run on any OS)
add_executable(chessvlm_tests tests/tests.cpp)
target_link_libraries(chessvlm_tests PRIVATE cvcore)
enable_testing()
add_test(NAME core COMMAND chessvlm_tests "${CMAKE_CURRENT_SOURCE_DIR}")

if(WIN32)
    # ------------------------------------------------------------------------- overlay process
    add_executable(chessvlm
        src/main.cpp
        src/app/live_app.cpp
        src/platform/win_util.cpp
        src/platform/screen_capture.cpp
        src/platform/overlay_window.cpp
        src/platform/http.cpp
        src/platform/hotkeys.cpp
        src/platform/engine_proc.cpp
        src/platform/select_region.cpp
        assets/chessvlm.rc
    )
    target_link_libraries(chessvlm PRIVATE cvcore user32 gdi32 winhttp gdiplus ole32 shell32 shlwapi)
    target_compile_definitions(chessvlm PRIVATE UNICODE _UNICODE CHESSVLM_VERSION="${PROJECT_VERSION}")

    # ------------------------------------------------------------------------- NURSULTAN CLIENT launcher
    add_executable(NursultanClient WIN32
        src/launcher/launcher.cpp
        src/platform/win_util.cpp
        src/platform/http.cpp
        assets/chessvlm.rc
    )
    target_link_libraries(NursultanClient PRIVATE cvcore user32 gdi32 winhttp gdiplus comdlg32 comctl32 ole32 shell32 shlwapi)
    target_compile_definitions(NursultanClient PRIVATE UNICODE _UNICODE CHESSVLM_VERSION="${PROJECT_VERSION}")

    install(TARGETS chessvlm NursultanClient RUNTIME DESTINATION .)
    install(FILES data/cnn.bin DESTINATION data)
endif()
