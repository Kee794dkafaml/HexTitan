#pragma once

#include "HexBoard.hpp"
#include "Types.hpp"

#include <cmath>
#include <vector>
#include <memory>
#include <chrono>
#include <random>
#include <algorithm>
#include <limits>

namespace HexTitan {

struct MCTSNode {
    int move;                                       // Move that led to this node (-1 for root)
    MCTSNode* parent;                               // Raw pointer to parent
    std::vector<std::unique_ptr<MCTSNode>> children;
    double wins;                                    // Wins for playerJustMoved
    int visits;                                     // Number of times this node was visited
    std::vector<int> untriedMoves;                  // Moves not yet expanded
    Player playerJustMoved;                         // Player who made 'move' to reach this node

    explicit MCTSNode(int m = -1, MCTSNode* p = nullptr, Player player = Player::None)
        : move(m), parent(p), wins(0.0), visits(0), playerJustMoved(player) {}

    [[nodiscard]] bool isFullyExpanded() const noexcept {
        return untriedMoves.empty();
    }

    [[nodiscard]] bool isTerminal() const noexcept {
        return children.empty() && untriedMoves.empty();
    }

    [[nodiscard]] MCTSNode* selectChild(double explorationConstant) const noexcept {
        MCTSNode* best = nullptr;
        double bestUCT = -std::numeric_limits<double>::infinity();

        const double logParentVisits = std::log(static_cast<double>(visits));

        for (const auto& child : children) {
            if (child->visits == 0) {
                // Unvisited children have infinite UCT value
                return child.get();
            }

            // UCT formula: win_rate + C * sqrt(ln(parent_visits) / child_visits)
            // wins/visits is from the child's perspective (playerJustMoved)
            const double winRate = child->wins / static_cast<double>(child->visits);
            const double exploration = explorationConstant * std::sqrt(logParentVisits / static_cast<double>(child->visits));
            const double uct = winRate + exploration;

            if (uct > bestUCT) {
                bestUCT = uct;
                best = child.get();
            }
        }

        return best;
    }

    MCTSNode* addChild(int childMove, Player movingPlayer) {
        auto child = std::make_unique<MCTSNode>(childMove, this, movingPlayer);
        MCTSNode* ptr = child.get();
        children.push_back(std::move(child));

        // Remove from untried moves (swap-and-pop for efficiency)
        auto it = std::find(untriedMoves.begin(), untriedMoves.end(), childMove);
        if (it != untriedMoves.end()) {
            *it = untriedMoves.back();
            untriedMoves.pop_back();
        }

        return ptr;
    }
};

class MCTS {
public:
    MCTS() = delete;

    static constexpr double EXPLORATION_CONSTANT = 1.414;

    [[nodiscard]] static int getBestMove(const HexBoard& rootState, int timeLimitMs = 1000) {
        // Thread-local random engine for performance
        thread_local std::mt19937 rng(std::random_device{}());

        // Root node: no move was made to reach it, so playerJustMoved is the opponent
        // (conceptually, the opponent "passed" to give us this position)
        const Player rootOpponent = (rootState.sideToMove == Player::Red) ? Player::Blue : Player::Red;
        auto root = std::make_unique<MCTSNode>(-1, nullptr, rootOpponent);
        initializeUntriedMoves(root.get(), rootState);

        const auto startTime = std::chrono::steady_clock::now();
        const auto timeLimit = std::chrono::milliseconds(timeLimitMs);

        // MCTS main loop
        while (true) {
            // Check time limit
            const auto elapsed = std::chrono::steady_clock::now() - startTime;
            if (elapsed >= timeLimit) {
                break;
            }

            // Copy the root state for this iteration
            HexBoard state = rootState;
            MCTSNode* node = root.get();

            // 1. SELECTION: Traverse tree using UCT until we find an unexpanded node
            while (node->isFullyExpanded() && !node->children.empty()) {
                node = node->selectChild(EXPLORATION_CONSTANT);
                if (node->move >= 0) {
                    state.doMove(node->move);
                }
            }

            // 2. EXPANSION: If node has untried moves, expand one
            if (!node->untriedMoves.empty()) {
                // Pick a random untried move
                std::uniform_int_distribution<size_t> dist(0, node->untriedMoves.size() - 1);
                const size_t idx = dist(rng);
                const int move = node->untriedMoves[idx];

                // The player making this move is state.sideToMove
                const Player movingPlayer = state.sideToMove;

                // Create child node with the player who made the move
                node = node->addChild(move, movingPlayer);
                state.doMove(move);

                // Initialize untried moves for the new child
                initializeUntriedMoves(node, state);
            }

            // 3. SIMULATION: Play out randomly from current state
            const Player winner = simulate(state, rng);

            // 4. BACKPROPAGATION: Update statistics up the tree
            backpropagate(node, winner);
        }

        // Select the move with the most visits (most robust child)
        return selectMostVisitedMove(root.get());
    }

private:
    static void initializeUntriedMoves(MCTSNode* node, const HexBoard& state) {
        node->untriedMoves.clear();
        node->untriedMoves.reserve(NUM_CELLS);

        for (int i = 0; i < NUM_CELLS; ++i) {
            if (state.isCellEmpty(i)) {
                node->untriedMoves.push_back(i);
            }
        }
    }

    [[nodiscard]] static Player simulate(HexBoard state, std::mt19937& rng) {
        // Check if game is already over
        if (state.checkWin(Player::Red)) return Player::Red;
        if (state.checkWin(Player::Blue)) return Player::Blue;

        // Collect all empty cells
        std::vector<int> moves;
        moves.reserve(NUM_CELLS);
        for (int i = 0; i < NUM_CELLS; ++i) {
            if (state.isCellEmpty(i)) {
                moves.push_back(i);
            }
        }

        // Pure random playout
        while (!moves.empty()) {
            // Pick random move using Fisher-Yates-style selection
            std::uniform_int_distribution<size_t> dist(0, moves.size() - 1);
            const size_t idx = dist(rng);
            const int move = moves[idx];

            // Remove from available moves (swap and pop)
            moves[idx] = moves.back();
            moves.pop_back();

            const Player currentPlayer = state.sideToMove;
            state.doMove(move);

            // Check for win immediately after move
            if (state.checkWin(currentPlayer)) {
                return currentPlayer;
            }
        }

        // Draw (shouldn't happen in Hex - it's a proven first-player win game)
        return Player::None;
    }

    static void backpropagate(MCTSNode* node, Player winner) {
        // Perspective-based scoring: each node tracks wins for playerJustMoved
        while (node != nullptr) {
            ++node->visits;

            if (winner != Player::None) {
                // Award win to nodes where playerJustMoved matches the winner
                if (winner == node->playerJustMoved) {
                    node->wins += 1.0;
                }
                // Note: no points for opponent's win (zero-sum)
            } else {
                // Draw - give half point (edge case, Hex has no draws)
                node->wins += 0.5;
            }

            node = node->parent;
        }
    }

    [[nodiscard]] static int selectMostVisitedMove(const MCTSNode* root) {
        int bestMove = -1;
        int mostVisits = -1;

        for (const auto& child : root->children) {
            if (child->visits > mostVisits) {
                mostVisits = child->visits;
                bestMove = child->move;
            }
        }

        return bestMove;
    }
};

} // namespace HexTitan
