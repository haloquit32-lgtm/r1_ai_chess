// cnn.hpp — the board reader network (64 square crops -> 13 piece classes + last-move
// highlight head), weights loaded from data/cnn.bin (converted from the trained cnn.npz).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vision {

class Cnn {
public:
    bool load(const std::string& path, std::string* err = nullptr);
    bool loaded() const { return loaded_; }
    int input_size() const { return size_; }
    bool has_highlight_head() const { return has_hl_; }

    // cells: count x (size*size*3) uint8 BGR crops -> logits (13) per cell and, when the
    // weights have the highlight head, one logit per cell.
    void forward(const uint8_t* cells, int count, std::vector<float>& logits,
                 std::vector<float>* highlight) const;

private:
    bool loaded_ = false;
    int size_ = 24;
    bool has_hl_ = false;
    // W1 (12,3,3,3) b1; W2 (24,12,3,3) b2; W3 (864,64) b3; W4 (64,13) b4; W4h (64) b4h
    std::vector<float> W1, b1, W2, b2, W3, b3, W4, b4, W4h, b4h;
    static bool read_tensor(const std::vector<uint8_t>& buf, size_t& off, std::string name,
                            std::vector<float>& out, int expect_ndims, std::initializer_list<int> dims);
};

}  // namespace vision
