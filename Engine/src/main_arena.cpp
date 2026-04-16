// =============================================================================
// HexTitan - Arena Evaluator (Gatekeeper)
//
// Headless referee that pits two ONNX models against each other to determine
// if a candidate model is stronger than the current best.  Colors alternate
// every game for fairness.  Outputs a parsable result line for the Python
// orchestrator (auto_trainer.py).
//
// Usage: HexTitan_Arena.exe <best_model> <candidate_model> <num_games>
// =============================================================================

#include "core/MCTS.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

using namespace HexTitan;

// ---------------------------------------------------------------------------
// Configuration – pure exploitation for strength measurement
// ---------------------------------------------------------------------------
static std::optional<std::string> getEnvString(const char* name)
{
#ifdef _WIN32
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) {
        return std::nullopt;
    }

    std::string value(raw);
    std::free(raw);
    return value;
#else
    const char* raw = std::getenv(name);
    if (raw == nullptr) {
        return std::nullopt;
    }

    return std::string(raw);
#endif
}

static int getEnvInt(const char* name, int fallback, int minValue = 1)
{
    const auto raw = getEnvString(name);
    if (!raw) {
        return fallback;
    }

    try {
        return std::max(std::stoi(*raw), minValue);
    } catch (...) {
        std::cerr << "[Arena] WARNING: Invalid integer env " << name
                  << "=" << *raw << ", using " << fallback << "\n";
        return fallback;
    }
}

static float getEnvFloat(const char* name, float fallback, float minValue = 0.001f)
{
    const auto raw = getEnvString(name);
    if (!raw) {
        return fallback;
    }

    try {
        return std::max(std::stof(*raw), minValue);
    } catch (...) {
        std::cerr << "[Arena] WARNING: Invalid float env " << name
                  << "=" << *raw << ", using " << fallback << "\n";
        return fallback;
    }
}

static const int   SIMULATIONS_PER_MOVE = getEnvInt("HEXTITAN_ARENA_SIMS", 400);
static const int   NUM_THREADS          = getEnvInt("HEXTITAN_ARENA_THREADS", 7);
static const int   BATCH_SIZE           = getEnvInt("HEXTITAN_ARENA_BATCH", 16);
static const float TEMPERATURE          = getEnvFloat("HEXTITAN_ARENA_TEMP", 0.01f);

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    // ---- Argument parsing ------------------------------------------------
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <best_model.onnx> <candidate_model.onnx> <num_games>\n";
        return 1;
    }

    const std::string bestPath      = argv[1];
    const std::string candidatePath = argv[2];
    const int numGames              = std::atoi(argv[3]);

    if (numGames <= 0) {
        std::cerr << "[Arena] ERROR: num_games must be a positive integer.\n";
        return 1;
    }

    if (!std::filesystem::exists(bestPath)) {
        std::cerr << "[Arena] ERROR: Best model not found: " << bestPath << "\n";
        return 1;
    }
    if (!std::filesystem::exists(candidatePath)) {
        std::cerr << "[Arena] ERROR: Candidate model not found: "
                  << candidatePath << "\n";
        return 1;
    }

    std::cout << "=========================================================\n"
              << "  HexTitan Arena - Model Evaluation\n"
              << "=========================================================\n"
              << "  Best model     : " << bestPath << "\n"
              << "  Candidate model: " << candidatePath << "\n"
              << "  Games          : " << numGames << "\n"
              << "  Sims/move      : " << SIMULATIONS_PER_MOVE << "\n"
              << "  Temperature    : " << TEMPERATURE << "\n"
              << "  Threads        : " << NUM_THREADS << "\n"
              << "=========================================================\n\n";

    // ---- Load both neural networks --------------------------------------
    std::unique_ptr<hextitan::NeuralNet> bestNet;
    std::unique_ptr<hextitan::NeuralNet> candidateNet;

    try {
        std::cout << "[Arena] Loading best model...\n";
        bestNet = std::make_unique<hextitan::NeuralNet>(bestPath);
        std::cout << "[Arena] Best model loaded. CUDA: "
                  << (bestNet->IsUsingCUDA() ? "Yes" : "No") << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[Arena] FATAL: Failed to load best model: "
                  << e.what() << "\n";
        return 1;
    }

    try {
        std::cout << "[Arena] Loading candidate model...\n";
        candidateNet = std::make_unique<hextitan::NeuralNet>(candidatePath);
        std::cout << "[Arena] Candidate model loaded. CUDA: "
                  << (candidateNet->IsUsingCUDA() ? "Yes" : "No") << "\n\n";
    } catch (const std::exception& e) {
        std::cerr << "[Arena] FATAL: Failed to load candidate model: "
                  << e.what() << "\n";
        return 1;
    }

    // ---- Arena match loop -----------------------------------------------
    int candidateWins = 0;
    int bestWins      = 0;
    const auto startTime = std::chrono::steady_clock::now();

    for (int gameIdx = 0; gameIdx < numGames; ++gameIdx) {
        const auto gameStart = std::chrono::steady_clock::now();

        // Color alternation for fairness:
        //   Even games: Candidate = Red (first), Best = Blue
        //   Odd games:  Best = Red (first), Candidate = Blue
        const bool candidateIsRed = (gameIdx % 2 == 0);

        HexBoard board;

        while (true) {
            // Determine which net plays this turn
            const bool isRedTurn = (board.sideToMove == Player::Red);
            hextitan::NeuralNet* activeNet =
                (isRedTurn == candidateIsRed)
                    ? candidateNet.get()
                    : bestNet.get();

            auto result = MCTS::runSelfPlaySearch(
                board, activeNet, SIMULATIONS_PER_MOVE,
                TEMPERATURE, NUM_THREADS, BATCH_SIZE);

            board.doMove(result.selectedMove);

            // Check if the player who just moved has won
            const Player lastMover =
                (board.sideToMove == Player::Red) ? Player::Blue : Player::Red;

            if (board.checkWin(lastMover)) {
                const bool redWon = (lastMover == Player::Red);
                if (redWon == candidateIsRed) {
                    ++candidateWins;
                } else {
                    ++bestWins;
                }

                const auto gameSec =
                    std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - gameStart).count();

                std::cout << "[Arena] Game " << (gameIdx + 1) << "/" << numGames
                          << " | Winner: " << (redWon ? "Red " : "Blue")
                          << "(" << (redWon == candidateIsRed ? "Candidate"
                                                              : "Best") << ")"
                          << " | Moves: " << board.moveCount
                          << " | Time: " << gameSec << "s"
                          << " | Score: C" << candidateWins
                          << "-B" << bestWins
                          << "\n";
                break;
            }
        }
    }

    // ---- Summary & parsable result --------------------------------------
    const auto totalTime = std::chrono::steady_clock::now() - startTime;
    const auto totalSec  = std::chrono::duration_cast<std::chrono::seconds>(
                               totalTime).count();
    const float winRate  = static_cast<float>(candidateWins)
                         / static_cast<float>(numGames);

    std::cout << "\n=========================================================\n"
              << "  Arena Complete\n"
              << "=========================================================\n"
              << "  Candidate wins: " << candidateWins << "/" << numGames << "\n"
              << "  Best wins     : " << bestWins << "/" << numGames << "\n"
              << "  Win rate      : " << std::fixed << std::setprecision(2)
              << (winRate * 100.0f) << "%\n"
              << "  Total time    : " << totalSec / 60 << "m "
              << totalSec % 60 << "s\n"
              << "=========================================================\n\n";

    // Parsable output line for the Python orchestrator
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "[ARENA_RESULT] CandidateWins: " << candidateWins
              << " TotalGames: " << numGames
              << " WinRate: " << winRate << "\n";

    return 0;
}
