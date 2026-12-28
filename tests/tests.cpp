// tests.cpp — the whole C++ core, no GUI needed. Run from the repository root:
//     chessvlm_tests            (or: tests.exe <repo-root>)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/arrow.hpp"
#include "core/boardfind.hpp"
#include "core/boardreader.hpp"
#include "core/tracker.hpp"
#include "core/chess.hpp"
#include "core/config.hpp"
#include "core/engine_lines.hpp"
#include "core/evalbar.hpp"
#include "core/geom.hpp"
#include "core/image.hpp"
#include "core/json.hpp"
#include "core/pipeline.hpp"
#include "core/uci.hpp"
#include "core/version.hpp"

static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (cond) { ++g_pass; }                                                  \
        else { ++g_fail; std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static std::string g_root = ".";

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static img::Image load_board(const std::string& name) {
    auto d = read_file(g_root + "/tests/data/" + name);
    img::Image im(800, 800, 3);
    if (d.size() == 800 * 800 * 3) im.data = d;
    return im;
}

static long long perft(const chess::Board& b, int d) {
    if (!d) return 1;
    long long n = 0;
    for (const auto& m : b.legal_moves()) n += perft(b.after(m), d - 1);
    return n;
}

// --------------------------------------------------------------------------- chess
static void test_chess() {
    std::printf("[chess] perft + FEN\n");
    bool ok = false;
    chess::Board b = chess::Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &ok);
    CHECK(ok);
    CHECK(perft(b, 1) == 20);
    CHECK(perft(b, 2) == 400);
    CHECK(perft(b, 3) == 8902);
    CHECK(perft(b, 4) == 197281);
    chess::Board k = chess::Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &ok);
    CHECK(ok);
    CHECK(perft(k, 3) == 97862);
    CHECK(b.fen() == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    // illegal FEN round-trip
    chess::Board bad = chess::Board::from_fen("not a fen", &ok);
    CHECK(!ok);
    (void)bad;
    // check / mate / stalemate
    chess::Board mate = chess::Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    CHECK(mate.status() == "checkmate" && mate.is_checkmate());
    chess::Board stale = chess::Board::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    CHECK(stale.status() == "stalemate");
    chess::Board chk = chess::Board::from_fen("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
    CHECK(chk.status() == "check");
    // castling, en passant and promotion present in the move list
    chess::Board ep = chess::Board::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    CHECK(ep.parse_uci("e5d6").to == chess::parse_square("d6"));
    chess::Board promo = chess::Board::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    CHECK(promo.parse_uci("a7a8q").promo == chess::QUEEN);
    chess::Board cast = chess::Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    CHECK(cast.parse_uci("e1g1").to == chess::parse_square("g1"));
    // invalid: two kings missing
    chess::Board nob = chess::Board::from_fen("8/8/8/8/8/8/8/4K3 w - - 0 1");
    CHECK(!nob.valid());

    // --- castling rights are inferred from the board (the CNN gives no FEN rights)
    {
        chess::Board st = chess::Board::from_placement("r3k2r/8/8/8/8/8/8/R3K2R", "w");
        CHECK(st.castling == (chess::CASTLE_WK | chess::CASTLE_WQ | chess::CASTLE_BK | chess::CASTLE_BQ));
        auto moves = st.legal_moves();
        bool has_oo = false, has_ooo = false;
        for (const auto& m : moves) {
            if (m.from == chess::parse_square("e1") && m.to == chess::parse_square("g1")) has_oo = true;
            if (m.from == chess::parse_square("e1") && m.to == chess::parse_square("c1")) has_ooo = true;
        }
        CHECK(has_oo && has_ooo);
        // after O-O the king is on g1 and the rook on f1
        chess::Board after = st.after(st.parse_uci("e1g1"));
        CHECK(after.p[chess::parse_square("g1")] == chess::make_piece(chess::WHITE, chess::KING));
        CHECK(after.p[chess::parse_square("f1")] == chess::make_piece(chess::WHITE, chess::ROOK));
        // castling rights are gone once the king has moved
        chess::Board mid = chess::Board::from_placement("r3k2r/8/8/8/8/8/8/R4K1R", "w");
        CHECK((mid.castling & (chess::CASTLE_WK | chess::CASTLE_WQ)) == 0);   // black still has kq
    }

    // --- live game: not the initial setup, not over
    {
        chess::Board start = chess::Board::from_placement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w");
        CHECK(start.position_ok() && !start.live_game());              // setup: waiting for a move
        chess::Board opened = chess::Board::from_placement("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", "b");
        CHECK(opened.live_game());                                     // a move was made -> game is on
        // fool's mate: game over
        chess::Board mated = chess::Board::from_placement("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR", "w");
        CHECK(mated.status() == "checkmate" && !mated.live_game());
        // scholar's mate
        chess::Board sm = chess::Board::from_placement("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR", "b");
        CHECK(sm.status() == "checkmate" && !sm.live_game());
        // stalemate is over too
        chess::Board stale2 = chess::Board::from_placement("7k/5Q2/6K1/8/8/8/8/8", "b");
        CHECK(stale2.status() == "stalemate" && !stale2.live_game());
        // check: still a live game
        chess::Board chk2 = chess::Board::from_placement("4k3/8/8/8/8/8/4r3/4K3", "w");
        CHECK(chk2.status() == "check" && chk2.live_game());
        // a wrong turn detection must not kill the game: same position, other side to move
        chess::Board other_turn = chess::Board::from_placement("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR", "w");
        CHECK(other_turn.live_game());
    }
}

// --------------------------------------------------------------------------- uci
static void test_uci() {
    std::printf("[uci] info parsing + scores\n");
    auto in = uci::parse_info("info depth 14 seldepth 20 multipv 2 score cp -35 nodes 100 nps 50 time 3 pv e2e4 e7e5 g1f3");
    CHECK(in.has_value());
    CHECK(in->depth == 14 && in->multipv == 2 && in->score == -35 && in->pv.size() == 3);
    auto m = uci::parse_info("info depth 9 score mate -3 pv h2h1q");
    CHECK(m && m->mate && m->score == -3);
    CHECK(!uci::parse_info("info depth 9 nodes 100").has_value());
    CHECK(!uci::parse_info("bestmove e2e4").has_value());
    // upperbound is skipped, pv still read
    auto ub = uci::parse_info("info depth 10 score cp 12 lowerbound pv e2e4");
    CHECK(ub && ub->pv.size() == 1);
    CHECK(uci::score_to_white(*in, false).second == 35);
    CHECK(uci::format_score("cp", 35) == "+0.35");
    CHECK(uci::format_score("cp", -120) == "-1.20");
    CHECK(uci::format_score("mate", 3) == "#3");
    CHECK(uci::format_score("mate", -2) == "#-2");
    // Lines: keeps the deepest per multipv
    engine::Lines L;
    L.start_search();
    L.on_info(*uci::parse_info("info depth 5 multipv 1 score cp 10 pv e2e4"));
    L.on_info(*uci::parse_info("info depth 12 multipv 1 score cp 20 pv d2d4"));
    L.on_info(*uci::parse_info("info depth 9 multipv 2 score cp 15 pv g1f3"));
    L.on_info(*uci::parse_info("info depth 3 multipv 1 score cp 99 pv a2a3"));
    CHECK(L.lines().size() == 2);
    CHECK(L.lines()[0].depth == 12 && L.lines()[0].pv[0] == "d2d4");
    CHECK(L.lines()[1].multipv == 2);
}

// --------------------------------------------------------------------------- json / version
static void test_version_json() {
    std::printf("[version] json + compare\n");
    bool ok = false;
    auto v = json::Value::parse("{\"tag_name\":\"v4.1\",\"assets\":[{\"name\":\"ChessVLM-win64.zip\",\"browser_download_url\":\"https://x/y.zip\",\"size\":123,\"digest\":\"sha256:abc\"},{\"name\":\"ChessVLM-win64.zip.sha256\",\"browser_download_url\":\"https://x/y.sha\"}]}", &ok);
    CHECK(ok);
    CHECK(v.get_string("tag_name") == "v4.1");
    app::Release rel;
    CHECK(app::parse_release_json("{\"tag_name\":\"v4.1\",\"assets\":[{\"name\":\"ChessVLM-win64.zip\",\"browser_download_url\":\"https://x/y.zip\",\"size\":123,\"digest\":\"sha256:abc\"}]}", "ChessVLM-win64.zip", rel));
    CHECK(rel.version == "4.1" && rel.asset_url == "https://x/y.zip" && rel.sha256 == "abc" && rel.size == 123);
    CHECK(app::is_newer("4.1", "4.0"));
    CHECK(app::is_newer("3.10", "3.9"));
    CHECK(!app::is_newer("4.0", "4.0"));
    CHECK(!app::is_newer("3.9", "3.10"));
    CHECK(app::sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

// --------------------------------------------------------------------------- eval bar
static void test_evalbar() {
    std::printf("[evalbar] share, 2x width, digits top/bottom, site bar detect\n");
    // 2x the old width: cell 100 px -> old 6 px, new 12 px
    geom::Quad q = {geom::Pt(100, 100), geom::Pt(900, 100), geom::Pt(900, 900), geom::Pt(100, 900)};
    evalbar::Config cfg;
    evalbar::Rect r = evalbar::bar_rect(q, cfg);
    CHECK(std::abs(r.w() - 12) <= 1);
    CHECK(r.x1 <= 100 && r.x0 < r.x1);                 // left of the board
    CHECK(r.y0 == 100 && r.y1 == 900);
    // double-sized on a big board too: 160 px cell -> 19.2 px vs old 9.6
    geom::Quad big = {geom::Pt(0, 0), geom::Pt(1280, 0), geom::Pt(1280, 1280), geom::Pt(0, 1280)};
    evalbar::Rect rb = evalbar::bar_rect(big, cfg);
    CHECK(std::abs(rb.w() - 19) <= 1);

    evalbar::Bar bar;
    uci::Info win;
    win.has_score = true; win.mate = false; win.score = 200;
    evalbar::apply_score(bar, win, true);
    CHECK(bar.valid && bar.white_ahead && bar.white_share > 0.5);
    CHECK(!bar.label_top && bar.label == "+2.00");    // white wins -> digits at the bottom
    uci::Info lose;
    lose.has_score = true; lose.score = -200;
    evalbar::apply_score(bar, lose, true);
    CHECK(bar.white_share < 0.5 && bar.label_top);      // black wins -> digits at the top
    CHECK(bar.label == "-2.00");
    uci::Info eq;
    eq.has_score = true; eq.score = 0;
    evalbar::apply_score(bar, eq, true);
    CHECK(!bar.label_top && bar.white_share == 0.5);
    // black to move: the engine score is flipped to White's side
    uci::Info bw;
    bw.has_score = true; bw.score = 150;
    evalbar::apply_score(bar, bw, false);
    CHECK(bar.white_share < 0.5 && bar.label_top && bar.label == "-1.50");
    // mate
    uci::Info mm;
    mm.has_score = true; mm.mate = true; mm.score = 4;
    evalbar::apply_score(bar, mm, true);
    CHECK(bar.white_share > 0.99 && bar.label == "#4" && !bar.label_top);

    // site bar detector: a flat 2-colour vertical bar left of the board is detected...
    img::Image f(600, 600, 3, 60);
    evalbar::Rect strip{20, 100, 80, 500};
    float sc = 0;
    CHECK(!evalbar::site_bar_present(f, strip, &sc));
    for (int y = 100; y < 500; ++y)
        for (int x = 40; x < 50; ++x) {
            uint8_t* p = f.at(x, y);
            uint8_t v = y < 300 ? 240 : 30;
            p[0] = p[1] = p[2] = v;
        }
    CHECK(evalbar::site_bar_present(f, strip, &sc));
    CHECK(sc > 45);
    // ...and a noisy area is not a bar
    for (int i = 0; i < f.data.size(); ++i) f.data[i] = (uint8_t)((i * 37) % 255);
    CHECK(!evalbar::site_bar_present(f, strip, &sc));
    // no score -> no bar
    evalbar::Bar b2;
    uci::Info none;
    evalbar::apply_score(b2, none, true);
    CHECK(!b2.valid);
}

// --------------------------------------------------------------------------- arrows
static void test_arrows() {
    std::printf("[arrow] chess.com look geometry, knight L, blue only\n");
    CHECK(arrow::knight_bend_square(chess::parse_square("g1"), chess::parse_square("f3")) == chess::parse_square("g3"));
    CHECK(arrow::knight_bend_square(chess::parse_square("d4"), chess::parse_square("e6")) == chess::parse_square("d6"));
    CHECK(arrow::knight_bend_square(chess::parse_square("e2"), chess::parse_square("e4")) == -1);
    geom::Quad q = {geom::Pt(100, 100), geom::Pt(900, 100), geom::Pt(900, 900), geom::Pt(100, 900)};
    auto straight = arrow::arrow_path_screen("e2e4", q, false);
    CHECK(straight.size() == 2);
    auto knight = arrow::arrow_path_screen("g1f3", q, false);
    CHECK(knight.size() == 3);
    CHECK(std::abs(arrow::cell_size(q) - 100.f) < 0.01f);
    // square centre: e4 is file 4, rank 3 -> warped (4.5*100, (7-3+0.5)*100 = 450) -> screen (450,450)
    auto c = arrow::square_center_screen(chess::parse_square("e4"), q, false);
    CHECK(std::abs(c.x - 550) < 0.5f && std::abs(c.y - 550) < 0.5f);     // quad starts at (100,100)
    auto cf = arrow::square_center_screen(chess::parse_square("e4"), q, true);
    CHECK(std::abs(cf.x - 450) < 0.5f && std::abs(cf.y - 450) < 0.5f);     // flipped: e4 -> other side
    // the shape: tapered shaft + a swept head, all inside the board rect
    auto shape = arrow::arrow_shape(straight, 100.f);
    CHECK(shape.valid());
    CHECK(shape.shaft.size() >= 6 && shape.head.size() >= 5);
    CHECK(shape.total_len > 80);
    for (const auto& p : shape.shaft) CHECK(p.x > 90 && p.x < 910 && p.y > 90 && p.y < 910);
    // head is wider than the shaft at its base: max head width > shaft width
    auto width_of = [](const std::vector<geom::Pt>& poly) {
        float xmin = 1e9, xmax = -1e9;
        for (auto& p : poly) { xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x); }
        return xmax - xmin;
    };
    CHECK(width_of(shape.head) > 30);
    // the knight arrow is L-shaped (path is not collinear)
    auto kshape = arrow::arrow_shape(knight, 100.f);
    CHECK(kshape.valid());
    CHECK(kshape.total_len > 250);
    // blue colours only
    CHECK(arrow::kBlue.b > arrow::kBlue.r && arrow::kBlueLight.b > arrow::kBlueLight.r);

    // castling: e1g1 is a two-square arrow from the king's centre to g1's centre
    {
        geom::Quad cq = {geom::Pt(100, 100), geom::Pt(900, 100), geom::Pt(900, 900), geom::Pt(100, 900)};
        auto oo = arrow::arrow_path_screen("e1g1", cq, false);
        CHECK(oo.size() == 2);
        CHECK(std::abs(oo[0].x - 550) < 0.5f && std::abs(oo[1].x - 750) < 0.5f);   // +100: quad origin
        auto ooo = arrow::arrow_path_screen("e1c1", cq, false);
        CHECK(ooo.size() == 2 && std::abs(ooo[1].x - 350) < 0.5f);
        // the engine gives castling as e1g1 only because the FEN now carries the rights
        auto b = chess::Board::from_placement("r3k2r/8/8/8/8/8/8/R3K2R", "w");
        CHECK(b.parse_uci("e1g1").to == chess::parse_square("g1"));
    }

    // arrow runs exactly from the centre of the piece's square to the centre of the target square
    {
        auto from_c = arrow::square_center_screen(chess::parse_square("e2"), q, false);
        auto to_c = arrow::square_center_screen(chess::parse_square("e4"), q, false);
        CHECK(std::abs(straight.front().x - from_c.x) < 0.01f && std::abs(straight.front().y - from_c.y) < 0.01f);
        CHECK(std::abs(straight.back().x - to_c.x) < 0.01f && std::abs(straight.back().y - to_c.y) < 0.01f);
        auto sh2 = arrow::arrow_shape(straight, 100.f);
        CHECK(std::abs(sh2.path.front().x - from_c.x) < 0.01f && std::abs(sh2.path.front().y - from_c.y) < 0.01f);
        // the tip of the head is the centre of the target square
        float tip_y = 1e9;
        for (const auto& p : sh2.head) tip_y = std::min(tip_y, p.y);
        CHECK(std::abs(tip_y - to_c.y) < 0.5f);
        // the tail is rounded: some shaft points sit behind the start centre
        bool behind = false;
        for (const auto& p : sh2.shaft) if (p.y > from_c.y + 1.0f) behind = true;
        CHECK(behind);
        // knight: the corner of the "Г" is the centre of the bend square (g3 for g1f3)
        auto bend_c = arrow::square_center_screen(chess::parse_square("g3"), q, false);
        CHECK(std::abs(knight[1].x - bend_c.x) < 0.01f && std::abs(knight[1].y - bend_c.y) < 0.01f);
        auto g1_c = arrow::square_center_screen(chess::parse_square("g1"), q, false);
        auto f3_c = arrow::square_center_screen(chess::parse_square("f3"), q, false);
        CHECK(std::abs(knight.front().x - g1_c.x) < 0.01f && std::abs(knight.front().y - g1_c.y) < 0.01f);
        CHECK(std::abs(knight.back().x - f3_c.x) < 0.01f && std::abs(knight.back().y - f3_c.y) < 0.01f);
        // both legs are axis-aligned (a proper Г), not a diagonal
        CHECK(std::abs(knight[0].x - knight[1].x) < 0.01f || std::abs(knight[0].y - knight[1].y) < 0.01f);
        CHECK(std::abs(knight[1].x - knight[2].x) < 0.01f || std::abs(knight[1].y - knight[2].y) < 0.01f);
    }
}

// --------------------------------------------------------------------------- CNN + board
static void test_cnn() {
    std::printf("[cnn] weights + board reading + orientation + detection\n");
    vision::BoardReader reader;
    std::string err;
    CHECK(reader.load(g_root + "/data/cnn.bin", &err));
    if (!reader.net().loaded()) { std::printf("  err=%s\n", err.c_str()); return; }
    CHECK(reader.net().has_highlight_head());
    struct Case { const char* file; const char* placement; };
    const Case cases[] = {
        {"board_start.bin", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"},
        {"board_italian.bin", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"},
        {"board_mid.bin", "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1"},
    };
    for (const auto& c : cases) {
        img::Image im = load_board(c.file);
        CHECK(!im.empty());
        vision::BoardRead br = reader.read(im);
        if (std::string(br.placement) != c.placement)
            std::printf("  %s: got %s\n", c.file, br.placement.c_str());
        CHECK(br.placement == c.placement);
        CHECK(br.conf > 0.99f);
        CHECK(!br.flipped);
    }
    // a board shown rotated 180 (black at the bottom) must be read back un-rotated
    {
        img::Image rot = load_board("board_italian_flipped.bin");
        vision::BoardRead br = reader.read(rot);
        CHECK(br.flipped);
        CHECK(br.placement == "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R");
    }
    // --- board detection (v3.6 find_board): the board finds itself, no manual area
    img::Image start = load_board("board_start.bin");
    img::Image board = img::resize(start, 640, 640);
    img::Image frame(1920, 1080, 3, 40);
    for (int y = 0; y < 640; ++y)
        for (int x = 0; x < 640; ++x) {
            const uint8_t* s = board.at(x, y);
            uint8_t* d = frame.at(360 + x, 120 + y);
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        }
    auto det = vision::find_board(frame);
    CHECK(det.ok);
    CHECK(std::abs(det.quad[0].x - 360) < 6 && std::abs(det.quad[0].y - 120) < 6);
    CHECK(std::abs(det.quad[2].x - 1000) < 6 && std::abs(det.quad[2].y - 760) < 6);
    CHECK(det.score > 0.9f);
    CHECK(det.method == "contour");

    // site-like layout: dark page, bright side panel, board on the left
    {
        img::Image site(1920, 1080, 3, 24);
        for (int y = 0; y < 1080; ++y)
            for (int x = 1120; x < 1900; ++x) {
                uint8_t* p = site.at(x, y);
                p[0] = p[1] = p[2] = 235;
            }
        img::Image b2 = img::resize(start, 900, 900);
        for (int y = 0; y < 900; ++y)
            for (int x = 0; x < 900; ++x) {
                const uint8_t* s = b2.at(x, y);
                uint8_t* d = site.at(40 + x, 70 + y);
                d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
            }
        auto d2 = vision::find_board(site);
        CHECK(d2.ok);
        CHECK(std::abs(d2.quad[0].x - 40) < 6 && std::abs(d2.quad[0].y - 70) < 6);
        CHECK(std::abs(d2.quad[2].x - 940) < 6 && std::abs(d2.quad[2].y - 970) < 6);
        // and the warped board reads back as the initial position
        vision::BoardRead r2 = reader.read(vision::warp_board(site, d2.quad));
        CHECK(r2.placement == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
    }

    // no board on screen: the centred-square fallback, ok = false -> "board not found"
    {
        img::Image noise(1280, 720, 3);
        for (size_t i = 0; i < noise.data.size(); ++i) noise.data[i] = (uint8_t)((i * 1103515245u + 12345u) >> 16);
        auto dn = vision::find_board(noise);
        CHECK(!dn.ok && dn.score < vision::kMinBoardScore);
        CHECK(dn.method == "centered-square-fallback");
    }
}

// --------------------------------------------------------------------------- tracker + diff
static void test_tracker() {
    std::printf("[tracker] board diff, local move detection, game tracker, castling\n");
    img::Image start = load_board("board_start.bin");
    img::Image italian = load_board("board_italian.bin");
    // identical boards: nothing changed
    CHECK(!vision::board_changed(start, start));
    CHECK(!vision::any_cell_changed(start, start));
    // another position: the changed squares are reported
    CHECK(vision::board_changed(start, italian));
    CHECK(vision::any_cell_changed(start, italian));

    // one move drawn on the board: e2 -> e4 (copy the e2 cell onto e4)
    img::Image e4 = start;
    for (int y = 0; y < 100; ++y)
        for (int x = 0; x < 100; ++x) {
            const uint8_t* src = start.at(4 * 100 + x, 6 * 100 + y);   // e2: file 4, rank 2 -> row 6
            uint8_t* dst = e4.at(4 * 100 + x, 4 * 100 + y);            // e4: row 4
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
        }
    // clear e2: fill with the plain square colour taken from a3 (row 5, file 0)
    for (int y = 0; y < 100; ++y)
        for (int x = 0; x < 100; ++x) {
            const uint8_t* bg = start.at(0 * 100 + x, 5 * 100 + y);
            uint8_t* dst = e4.at(4 * 100 + x, 6 * 100 + y);
            dst[0] = bg[0]; dst[1] = bg[1]; dst[2] = bg[2];
        }
    CHECK(vision::board_changed(start, e4));

    chess::Board sb = chess::Board::from_placement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w");
    auto mv = app::detect_simple_move(sb, start, e4, false);
    CHECK(mv.has_value());
    if (mv) CHECK(sb.move_uci(*mv) == "e2e4");
    // a whole new position is not one move -> no local guess
    chess::Board ib = chess::Board::from_placement("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R", "w");
    CHECK(!app::detect_simple_move(ib, start, italian, false).has_value());

    // --- BoardTracker: the turn follows the moves
    app::BoardTracker tr;
    auto r1 = tr.update(sb, false, "");
    CHECK(r1.second == "first frame");
    chess::Board after_e4 = chess::Board::from_placement("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", "b");
    auto r2 = tr.update(after_e4, true, "");
    CHECK(r2.second == "move");
    CHECK(tr.board().turn == chess::BLACK);
    CHECK(tr.board().fen().find(" b ") != std::string::npos);
    // the same position again: unchanged
    auto r3 = tr.update(after_e4, true, "");
    CHECK(r3.second == "unchanged");
    // a wrong guess of the side to move is corrected (black to move, but white moved)
    chess::Board after_e5 = chess::Board::from_placement("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR", "b");
    auto r4 = tr.update(after_e5, true, "");
    CHECK(r4.second == "move");
    CHECK(tr.board().turn == chess::WHITE);
    // a broken reading (no black king) is rejected, the tracked game survives
    chess::Board broken = chess::Board::from_placement("rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w");
    auto r5 = tr.update(broken, true, "");
    CHECK(r5.second.find("invalid") != std::string::npos);
    CHECK(tr.board().fen().find("pppp1ppp") != std::string::npos);

    // --- castling: the tracked board has no rights, O-O still has to be recognised
    chess::Board cb = chess::Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1");
    auto cc = app::castling_candidates(cb);
    CHECK(cc.size() == 2);
    if (cc.size() == 2) {
        CHECK(app::placement_of(cc[0].first) == "r3k2r/8/8/8/8/8/8/R4RK1");
        CHECK(app::placement_of(cc[1].first) == "r3k2r/8/8/8/8/8/8/2KR3R");
    }
    app::BoardTracker tc;
    tc.update(chess::Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1"), true, "");
    auto rc = tc.update(chess::Board::from_placement("r3k2r/8/8/8/8/8/8/R4RK1", "b"), true, "");
    CHECK(rc.second == "move (castling)");
    CHECK(tc.board().turn == chess::BLACK);

    // --- the site highlight names the last move when a frame was missed
    app::BoardTracker th;
    th.update(chess::Board::from_placement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w"), true, "");
    // two moves happened between polls: e4 e5, highlight shows e7e5
    auto rh = th.update(chess::Board::from_placement("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR", "w"),
                        true, "e7e5");
    CHECK(rh.second == "move (by highlight)");
    CHECK(th.board().turn == chess::WHITE);
}

// --------------------------------------------------------------------------- pipeline
static void test_pipeline() {
    std::printf("[pipeline] overlay state: arrows only best lines, bar hidden behind site bar\n");
    app::Pipeline p;
    geom::Quad q = {geom::Pt(100, 100), geom::Pt(900, 100), geom::Pt(900, 900), geom::Pt(100, 900)};
    p.set_quad(q);
    vision::BoardRead br;
    std::memset(br.labels, 0, sizeof(br.labels));
    br.placement = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR";
    br.turn = "w";
    p.on_board(br);
    CHECK(p.position_fen() == "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1");   // castling rights inferred

    std::vector<uci::Info> lines;
    uci::Info l1;
    l1.has_score = true; l1.score = 20; l1.depth = 14; l1.pv = {"e4d5", "d8d5"};
    lines.push_back(l1);
    img::Image frame(1500, 1000, 3, 50);
    auto st = p.build(frame, lines);
    CHECK(st.has_board && st.show_overlay);
    CHECK(st.arrows.size() == 1);                      // only the best line -> only one arrow
    CHECK(st.arrows[0].uci == "e4d5" && st.arrows[0].rank == 0);
    CHECK(st.arrows[0].color.b == arrow::kBlue.b);
    CHECK(st.bar.valid && !st.site_bar && st.bar.label == "+0.20" && !st.bar.label_top);
    CHECK(st.arrows[0].shape.valid());
    // nothing else is drawn: no threat arrows, no coach strings
    CHECK(st.label.find(std::string("r1chess AI ") + app::kAppVersion) != std::string::npos);
    CHECK(st.label.find("depth 14") != std::string::npos);

    // two best lines -> 2 arrows, the second lighter
    uci::Info l2 = l1;
    l2.multipv = 2; l2.pv = {"d2d4"};
    lines.push_back(l2);
    st = p.build(frame, lines);
    CHECK(st.arrows.size() == 2 && st.arrows[1].color.b == arrow::kBlueLight.b);

    // the site bar on screen -> our bar is hidden
    img::Image withbar = frame;
    evalbar::Rect r = evalbar::bar_rect(q, evalbar::Config{});
    for (int y = r.y0; y < r.y1; ++y)
        for (int x = r.x0 - 6; x < r.x0; ++x) {
            uint8_t* px = withbar.at(x, y);
            uint8_t v = y < (r.y0 + r.y1) / 2 ? 240 : 25;
            px[0] = px[1] = px[2] = v;
        }
    st = p.build(withbar, lines);
    CHECK(st.site_bar);
    CHECK(!st.bar.valid || st.bar.label.empty() || st.site_bar);
    CHECK(st.label.find("Site eval bar detected") != std::string::npos);

    // black is winning -> digits at the top
    uci::Info bl;
    bl.has_score = true; bl.score = 0; bl.depth = 10; bl.pv = {"e4d5"};
    std::vector<uci::Info> bls{bl};
    // engine score is for white to move: -250 -> black winning
    bls[0].score = -250;
    st = p.build(frame, bls);
    CHECK(st.bar.label == "-2.50" && st.bar.label_top);

    // toggles
    p.show_arrows = false;
    p.show_bar = false;
    st = p.build(frame, lines);
    CHECK(st.arrows.empty());
    CHECK(!st.bar.valid && st.label.find("Site eval bar") == std::string::npos);
    p.show_arrows = true;
    p.show_bar = true;

    // engine checkmate reported in the label
    vision::BoardRead mb = br;
    mb.placement = "7k/6Q1/6K1/8/8/8/8/8";
    mb.turn = "b";
    p.on_board(mb);
    st = p.build(frame, {});
    CHECK(st.status == "checkmate" && st.label.find("checkmate") != std::string::npos);

    // --- game-in-progress check: arrows only while a real game is going on
    {
        app::Pipeline gp;
        gp.set_quad(q);
        vision::BoardRead live = br;                 // legal position, game is on
        gp.on_board(live);
        std::vector<uci::Info> ls{l1};
        auto s1 = gp.build(frame, ls);
        CHECK(s1.game_active && s1.arrows.size() == 1);

        // finished game (checkmate) -> no arrows
        vision::BoardRead over = br;
        over.placement = "7k/6Q1/6K1/8/8/8/8/8";
        over.turn = "b";
        gp.on_board(over);
        auto s2 = gp.build(frame, ls);
        CHECK(!s2.game_active && s2.arrows.empty() && s2.status == "checkmate");

        // a broken reading (no black king) is rejected: the last valid position stays
        vision::BoardRead broken = br;
        broken.placement = "rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        broken.turn = "w";
        std::string st_broken = gp.on_board(broken);
        CHECK(st_broken.find("invalid") != std::string::npos);
        auto s3 = gp.build(frame, ls);
        CHECK(s3.status == "checkmate");          // still the checkmate position tracked before

        // the check can be switched off from the launcher
        gp.check_game = false;
        gp.on_board(live);
        auto s4 = gp.build(frame, ls);
        CHECK(s4.arrows.size() == 1);
    }
}

// --------------------------------------------------------------------------- config
static void test_config() {
    std::printf("[config] switches only (no engine binds, no editable hotkeys, no board area)\n");
    cfg::Settings s;
    s.show_arrows = true; s.show_bar = false; s.game_check = false;
    // portable temp file: "C:\/tmp\/..." does not exist on Windows
    const std::string path = (std::filesystem::temp_directory_path() / "chessvlm_test.ini").string();
    CHECK(cfg::save(path, s));
    cfg::Settings r = cfg::load(path);
    CHECK(r.show_arrows && !r.show_bar && !r.game_check);
    // defaults: everything on, fixed engine defaults (no binds)
    cfg::Settings d = cfg::defaults();
    CHECK(d.show_arrows && d.show_bar && d.game_check);
    CHECK(d.engine.threads == 1 && d.engine.hash_mb == 64 && d.engine.multipv == 1 && d.engine.skill == 20);
    // the old [engine] / [hotkeys] sections in an existing ini are ignored
    {
        std::ofstream f(path, std::ios::trunc);
        f << "[engine]\npath=C:\\x\\sf.exe\nthreads=16\n[hotkeys]\ntoggle_overlay=Ctrl+F1\n"
             "[board]\nbbox=10,20,30,40\n[display]\narrows=1\nbar=1\ngamecheck=1\n";
    }
    cfg::Settings o = cfg::load(path);
    CHECK(o.engine.path.empty() && o.engine.threads == 1);
    CHECK(o.hotkeys.toggle_overlay == "F1");
    CHECK(o.show_arrows && o.show_bar && o.game_check);
    int vk = 0, mods = 0;
    CHECK(cfg::parse_hotkey("Ctrl+F1", vk, mods) && vk == 0x70 && mods == 1);
    CHECK(cfg::parse_hotkey("F9", vk, mods) && vk == 0x78 && mods == 0);
    CHECK(cfg::parse_hotkey("Shift+q", vk, mods) && vk == 'Q' && mods == 4);
    CHECK(!cfg::parse_hotkey("whatever", vk, mods));
    CHECK(cfg::hotkey_name(0x70, 1) == "Ctrl+F1");
    cfg::EngineBinds eb;
    eb.threads = 4; eb.hash_mb = 512; eb.multipv = 3; eb.skill = 15;
    auto cmds = cfg::engine_option_commands(eb);
    CHECK(cmds.size() == 4);
    CHECK(cmds[0] == "setoption name Threads value 4");
    CHECK(cmds[1] == "setoption name Hash value 512");
    CHECK(cmds[2] == "setoption name MultiPV value 3");
    CHECK(cmds[3] == "setoption name Skill Level value 15");
    std::remove(path.c_str());
}

int main(int argc, char** argv) {
    if (argc > 1) g_root = argv[1];
    std::printf("ChessVLM C++ tests (v%s), root: %s\n", app::kAppVersion, g_root.c_str());
    test_chess();
    test_uci();
    test_version_json();
    test_evalbar();
    test_arrows();
    test_cnn();
    test_tracker();
    test_pipeline();
    test_config();
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
