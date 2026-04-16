#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cassert>

namespace HexTitan {

struct Bitboard {
    std::array<std::uint64_t, 2> val{0, 0}; // Low, High

    constexpr void set(int index) noexcept {
        assert(index >= 0 && index < 121);
        const auto word = static_cast<std::size_t>(index / 64);
        const auto offset = static_cast<std::uint64_t>(index % 64);
        val[word] |= (std::uint64_t{1} << offset);
    }

    constexpr void unset(int index) noexcept {
        assert(index >= 0 && index < 121);
        const auto word = static_cast<std::size_t>(index / 64);
        const auto offset = static_cast<std::uint64_t>(index % 64);
        val[word] &= ~(std::uint64_t{1} << offset);
    }

    [[nodiscard]] constexpr bool get(int index) const noexcept {
        assert(index >= 0 && index < 121);
        const auto word = static_cast<std::size_t>(index / 64);
        const auto offset = static_cast<std::uint64_t>(index % 64);
        return (val[word] >> offset) & 1u;
    }

    [[nodiscard]] constexpr int count() const noexcept {
        return static_cast<int>(std::popcount(val[0]) + std::popcount(val[1]));
    }

    [[nodiscard]] constexpr bool isEmpty() const noexcept {
        return (val[0] | val[1]) == 0u;
    }

    // Bitwise assignment operators
    constexpr Bitboard& operator&=(const Bitboard& other) noexcept {
        val[0] &= other.val[0];
        val[1] &= other.val[1];
        return *this;
    }

    constexpr Bitboard& operator|=(const Bitboard& other) noexcept {
        val[0] |= other.val[0];
        val[1] |= other.val[1];
        return *this;
    }

    constexpr Bitboard& operator^=(const Bitboard& other) noexcept {
        val[0] ^= other.val[0];
        val[1] ^= other.val[1];
        return *this;
    }

    // Equality operators
    [[nodiscard]] constexpr bool operator==(const Bitboard& other) const noexcept {
        return val[0] == other.val[0] && val[1] == other.val[1];
    }

    [[nodiscard]] constexpr bool operator!=(const Bitboard& other) const noexcept {
        return !(*this == other);
    }
};

// Bitwise operators returning new bitboards
[[nodiscard]] constexpr Bitboard operator&(Bitboard lhs, const Bitboard& rhs) noexcept {
    lhs &= rhs;
    return lhs;
}

[[nodiscard]] constexpr Bitboard operator|(Bitboard lhs, const Bitboard& rhs) noexcept {
    lhs |= rhs;
    return lhs;
}

[[nodiscard]] constexpr Bitboard operator^(Bitboard lhs, const Bitboard& rhs) noexcept {
    lhs ^= rhs;
    return lhs;
}

[[nodiscard]] constexpr Bitboard operator~(Bitboard bb) noexcept {
    bb.val[0] = ~bb.val[0];
    bb.val[1] = ~bb.val[1];
    return bb;
}

} // namespace HexTitan
