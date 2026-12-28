// win_util.hpp — paths, strings, small Win32 helpers.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>

namespace win {

std::wstring widen(const std::string& s);
std::string narrow(const std::wstring& s);

std::string exe_dir();                        // directory of the running executable (no trailing slash)
std::string app_data_dir();                   // %APPDATA%\ChessVLM (created)
std::string config_path();                    // %APPDATA%\ChessVLM\chessvlm.ini
std::string temp_dir();

bool file_exists(const std::string& path);
bool dir_exists(const std::string& path);
bool create_dir(const std::string& path);

// Downloads / temp helpers using wide paths
bool read_file(const std::string& path, std::string& out);
bool write_file(const std::string& path, const std::string& data);

// The bundled Stockfish next to the exe, if present.
std::string find_stockfish();

}  // namespace win
