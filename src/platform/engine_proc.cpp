#include "engine_proc.hpp"

#include <cstring>

namespace engine {

Stockfish::~Stockfish() { quit(); }

bool Stockfish::start(const std::string& path, std::string* err) {
    quit();
    if (path.empty() || !win::file_exists(path)) {
        if (err) *err = "Stockfish not found: " + path;
        return false;
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr;
    if (!CreatePipe(&in_r, &in_w, &sa, 0) || !CreatePipe(&out_r, &out_w, &sa, 0)) {
        if (err) *err = "CreatePipe failed";
        return false;
    }
    SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_r;
    si.hStdOutput = out_w;
    si.hStdError = out_w;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + win::widen(path) + L"\"";
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(in_r);
    CloseHandle(out_w);
    if (!ok) {
        CloseHandle(in_w);
        CloseHandle(out_r);
        if (err) *err = "CreateProcess failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }
    proc_ = pi.hProcess;
    CloseHandle(pi.hThread);
    in_ = in_w;
    out_ = out_r;
    alive_ = true;
    reader_ = std::thread([this] { reader(); });
    send("uci");
    send("isready");
    return true;
}

void Stockfish::send(const std::string& cmd) {
    if (!in_) return;
    std::string line = cmd + "\n";
    DWORD wrote = 0;
    WriteFile(in_, line.data(), (DWORD)line.size(), &wrote, nullptr);
}

void Stockfish::set_options(const cfg::EngineBinds& b) {
    for (const auto& c : cfg::engine_option_commands(b)) send(c);
    send("isready");
}

void Stockfish::set_position(const std::string& fen) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        lines_.start_search();
        fen_ = fen;
    }
    send("stop");
    send("position fen " + fen);
    send("go infinite");
}

std::string Stockfish::position() const {
    std::lock_guard<std::mutex> lk(mu_);
    return fen_;
}

void Stockfish::stop() { send("stop"); }

void Stockfish::quit() {
    if (proc_) {
        send("quit");
        alive_ = false;
        if (in_) { CloseHandle(in_); in_ = nullptr; }
        if (out_) {
            // closing the read end makes the blocked reader return
            CancelSynchronousIo(reader_.native_handle());
            CloseHandle(out_);
            out_ = nullptr;
        }
        if (reader_.joinable()) reader_.join();
        WaitForSingleObject(proc_, 1500);
        CloseHandle(proc_);
        proc_ = nullptr;
    } else if (reader_.joinable()) {
        reader_.join();
    }
    alive_ = false;
}

void Stockfish::reader() {
    std::string buf;
    char chunk[4096];
    DWORD got = 0;
    HANDLE h = out_;
    while (alive_.load() && h) {
        if (!ReadFile(h, chunk, sizeof(chunk), &got, nullptr) || got == 0) break;
        buf.append(chunk, got);
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.rfind("info", 0) == 0) {
                auto in = uci::parse_info(line);
                if (in) {
                    std::lock_guard<std::mutex> lk(mu_);
                    lines_.on_info(*in);
                }
            }
        }
    }
}

std::vector<uci::Info> Stockfish::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lines_.lines();
}

}  // namespace engine
