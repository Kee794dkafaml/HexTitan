#pragma once

#include <cstdint>

namespace HexTitan {

enum class Player : std::uint8_t { None = 0, Red = 1, Blue = 2 };
enum class CellState : std::uint8_t { Empty = 0, Red = 1, Blue = 2 };

constexpr int BOARD_SIZE = 11;
constexpr int NUM_CELLS = BOARD_SIZE * BOARD_SIZE; // 121

} // namespace HexTitan
