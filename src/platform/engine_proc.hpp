// engine_proc.hpp — Stockfish as a child process: UCI over pipes, info lines parsed in a
// reader thread into engine::Lines.
#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/config.hpp"
#include "core/engine_lines.hpp"
#include "win_util.hpp"

namespace engine {

class Stockfish {
public:
    ~Stockfish();
    bool start(const std::string& path, std::string* err = nullptr);
    bool running() const { return proc_ != nullptr && alive_.load(); }
    void send(const std::string& cmd);
    void set_options(const cfg::EngineBinds& b);
    // stop -> position fen -> go infinite; clears the previous lines
    void set_position(const std::string& fen);
    void stop();
    void quit();
    std::vector<uci::Info> snapshot() const;
    std::string position() const;

private:
    void reader();

    HANDLE proc_ = nullptr, in_ = nullptr, out_ = nullptr;
    std::thread reader_;
    std::atomic<bool> alive_{false};
    mutable std::mutex mu_;
    Lines lines_;
    std::string fen_;
};

}  // namespace engine
