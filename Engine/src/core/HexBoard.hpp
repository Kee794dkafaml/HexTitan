#pragma once

#include "Bitboard.hpp"
#include "Types.hpp"

#include <array>
#include <vector>
#include <cassert>
#include <algorithm>

namespace HexTitan {

// Virtual node indices for DSU border nodes
// Layout: [0..120] = board cells, [121..124] = virtual border nodes
inline constexpr int DSU_SIZE = NUM_CELLS + 4;
inline constexpr int RED_TOP = NUM_CELLS;      // 121 - Virtual top border (row 0)
inline constexpr int RED_BOTTOM = NUM_CELLS + 1; // 122 - Virtual bottom border (row 10)
inline constexpr int BLUE_LEFT = NUM_CELLS + 2;  // 123 - Virtual left border (col 0)
inline constexpr int BLUE_RIGHT = NUM_CELLS + 3; // 124 - Virtual right border (col 10)

class HexBoard {
public:
    Bitboard redPieces{};
    Bitboard bluePieces{};
    Player sideToMove{Player::Red};
    int moveCount{0};

private:
    // DSU parent arrays - separate for each player
    std::array<int, DSU_SIZE> redParent{};
    std::array<int, DSU_SIZE> blueParent{};

public:
    HexBoard() noexcept {
        initDSU();
    }

    // Copy constructor - default is fine since arrays are copyable
    HexBoard(const HexBoard&) = default;
    HexBoard& operator=(const HexBoard&) = default;
    HexBoard(HexBoard&&) = default;
    HexBoard& operator=(HexBoard&&) = default;

    void doMove(int move) noexcept {
        assert(move >= 0 && move < NUM_CELLS);
        assert(isCellEmpty(move));

        if (sideToMove == Player::Red) {
            redPieces.set(move);
            unionWithNeighbors(move, Player::Red);
            sideToMove = Player::Blue;
        } else {
            bluePieces.set(move);
            unionWithNeighbors(move, Player::Blue);
            sideToMove = Player::Red;
        }
        ++moveCount;
    }

    [[nodiscard]] bool isCellEmpty(int move) const noexcept {
        assert(move >= 0 && move < NUM_CELLS);
        return !redPieces.get(move) && !bluePieces.get(move);
    }

    [[nodiscard]] Player getPlayerAt(int move) const noexcept {
        assert(move >= 0 && move < NUM_CELLS);
        if (redPieces.get(move)) return Player::Red;
        if (bluePieces.get(move)) return Player::Blue;
        return Player::None;
    }

    [[nodiscard]] bool checkWin(Player player) const noexcept {
        if (player == Player::None) return false;

        if (player == Player::Red) {
            // Red wins if top border is connected to bottom border
            return findRed(RED_TOP) == findRed(RED_BOTTOM);
        } else {
            // Blue wins if left border is connected to right border
            return findBlue(BLUE_LEFT) == findBlue(BLUE_RIGHT);
        }
    }

    /// Convert the board to a canonical (3x11x11) float tensor for neural-net
    /// inference. The tensor is always from the "current player's" perspective,
    /// looking top-to-bottom. When it is Blue's turn the board is transposed so
    /// that left-right connectivity becomes top-bottom connectivity, matching the
    /// representation used during training (see Training/tensor_converter.py).
    void getCanonicalTensor(std::vector<float>& outTensor) const {
        outTensor.assign(3 * NUM_CELLS, 0.0f);

        float* plane0 = outTensor.data();                 // My stones
        float* plane1 = outTensor.data() + NUM_CELLS;     // Opponent stones
        float* plane2 = outTensor.data() + 2 * NUM_CELLS; // Color plane (all 1s)

        // Plane 2: always all 1.0 ("it's my turn")
        std::fill(plane2, plane2 + NUM_CELLS, 1.0f);

        if (sideToMove == Player::Red) {
            // Red's perspective - no transform needed.
            // Plane 0 = Red (my stones), Plane 1 = Blue (opponent).
            for (int i = 0; i < NUM_CELLS; ++i) {
                if (redPieces.get(i))  plane0[i] = 1.0f;
                if (bluePieces.get(i)) plane1[i] = 1.0f;
            }
        } else {
            // Blue's perspective - transpose the board (swap row/col).
            // Plane 0 = Blue stones (transposed), Plane 1 = Red stones (transposed).
            for (int row = 0; row < BOARD_SIZE; ++row) {
                for (int col = 0; col < BOARD_SIZE; ++col) {
                    const int origIdx  = row * BOARD_SIZE + col;
                    const int transIdx = col * BOARD_SIZE + row;
                    if (bluePieces.get(origIdx)) plane0[transIdx] = 1.0f;
                    if (redPieces.get(origIdx))  plane1[transIdx] = 1.0f;
                }
            }
        }
    }

private:
    void initDSU() noexcept {
        // Initialize all nodes to point to themselves
        for (int i = 0; i < DSU_SIZE; ++i) {
            redParent[i] = i;
            blueParent[i] = i;
        }

        // Connect border cells to virtual nodes
        for (int col = 0; col < BOARD_SIZE; ++col) {
            // Top row (row 0) -> RED_TOP
            const int topCell = col;
            redParent[topCell] = RED_TOP;

            // Bottom row (row 10) -> RED_BOTTOM
            const int bottomCell = (BOARD_SIZE - 1) * BOARD_SIZE + col;
            redParent[bottomCell] = RED_BOTTOM;
        }

        for (int row = 0; row < BOARD_SIZE; ++row) {
            // Left column (col 0) -> BLUE_LEFT
            const int leftCell = row * BOARD_SIZE;
            blueParent[leftCell] = BLUE_LEFT;

            // Right column (col 10) -> BLUE_RIGHT
            const int rightCell = row * BOARD_SIZE + (BOARD_SIZE - 1);
            blueParent[rightCell] = BLUE_RIGHT;
        }
    }

    // Find with path compression (mutable for path compression optimization)
    [[nodiscard]] int findRed(int x) const noexcept {
        // Path compression requires mutable parent, so we use const_cast
        // This is safe because path compression doesn't change the logical state
        auto& parent = const_cast<std::array<int, DSU_SIZE>&>(redParent);

        int root = x;
        while (parent[root] != root) {
            root = parent[root];
        }

        // Path compression
        while (parent[x] != root) {
            int next = parent[x];
            parent[x] = root;
            x = next;
        }

        return root;
    }

    [[nodiscard]] int findBlue(int x) const noexcept {
        auto& parent = const_cast<std::array<int, DSU_SIZE>&>(blueParent);

        int root = x;
        while (parent[root] != root) {
            root = parent[root];
        }

        // Path compression
        while (parent[x] != root) {
            int next = parent[x];
            parent[x] = root;
            x = next;
        }

        return root;
    }

    void unionRed(int a, int b) noexcept {
        const int rootA = findRed(a);
        const int rootB = findRed(b);
        if (rootA != rootB) {
            // Prefer virtual nodes as root (they have higher indices)
            if (rootA > rootB) {
                redParent[rootB] = rootA;
            } else {
                redParent[rootA] = rootB;
            }
        }
    }

    void unionBlue(int a, int b) noexcept {
        const int rootA = findBlue(a);
        const int rootB = findBlue(b);
        if (rootA != rootB) {
            // Prefer virtual nodes as root (they have higher indices)
            if (rootA > rootB) {
                blueParent[rootB] = rootA;
            } else {
                blueParent[rootA] = rootB;
            }
        }
    }

    void unionWithNeighbors(int cell, Player player) noexcept {
        const int row = cell / BOARD_SIZE;
        const int col = cell % BOARD_SIZE;

        // Neighbor offsets for hex grid (pointy-topped)
        // Directions: Top-Left, Top-Right, Left, Right, Bottom-Left, Bottom-Right
        constexpr int dRow[6] = {-1, -1, 0, 0, 1, 1};
        constexpr int dCol[6] = {0, 1, -1, 1, -1, 0};

        for (int i = 0; i < 6; ++i) {
            const int nRow = row + dRow[i];
            const int nCol = col + dCol[i];

            if (nRow >= 0 && nRow < BOARD_SIZE && nCol >= 0 && nCol < BOARD_SIZE) {
                const int neighbor = nRow * BOARD_SIZE + nCol;

                if (player == Player::Red) {
                    if (redPieces.get(neighbor)) {
                        unionRed(cell, neighbor);
                    }
                } else {
                    if (bluePieces.get(neighbor)) {
                        unionBlue(cell, neighbor);
                    }
                }
            }
        }
    }
};

} // namespace HexTitan
