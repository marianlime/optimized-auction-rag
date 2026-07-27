#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace auction {

// 256-bit item mask. Bit i corresponds to auction_items.bit_index i,
// matching the Python int-mask convention (bit i == 1 << i).
struct Mask256 {
    std::uint64_t w[4]{0, 0, 0, 0};

    bool intersects(const Mask256& other) const {
        return (w[0] & other.w[0]) | (w[1] & other.w[1]) |
               (w[2] & other.w[2]) | (w[3] & other.w[3]);
    }

    void set_union(const Mask256& other) {
        w[0] |= other.w[0];
        w[1] |= other.w[1];
        w[2] |= other.w[2];
        w[3] |= other.w[3];
    }

    void clear_bits_of(const Mask256& other) {
        w[0] &= ~other.w[0];
        w[1] &= ~other.w[1];
        w[2] &= ~other.w[2];
        w[3] &= ~other.w[3];
    }

    // Parse the fixed-width 64-char hex form produced by Python's
    // mask_to_hex (big-endian: first hex digit = most significant nibble).
    static Mask256 from_hex(std::string_view hex) {
        if (hex.size() != 64) {
            throw std::invalid_argument("mask hex must be 64 chars, got " +
                                        std::to_string(hex.size()));
        }

        Mask256 m;
        // hex[0..15] -> w[3] (most significant), ... hex[48..63] -> w[0]
        for (int word = 0; word < 4; ++word) {
            std::uint64_t v = 0;
            const std::size_t offset = static_cast<std::size_t>(3 - word) * 16;

            for (std::size_t i = 0; i < 16; ++i) {
                const char c = hex[offset + i];
                std::uint64_t nibble;

                if (c >= '0' && c <= '9')      nibble = static_cast<std::uint64_t>(c - '0');
                else if (c >= 'a' && c <= 'f') nibble = static_cast<std::uint64_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') nibble = static_cast<std::uint64_t>(c - 'A' + 10);
                else throw std::invalid_argument("invalid hex char in mask");

                v = (v << 4) | nibble;
            }

            m.w[word] = v;
        }

        return m;
    }
};

}  // namespace auction
