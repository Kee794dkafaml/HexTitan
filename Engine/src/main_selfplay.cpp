// =============================================================================
// HexTitan v3.1 – Self-Play Data Generator
//
// Headless self-play loop that generates training data (state, policy, value)
// for AlphaZero-style reinforcement learning.
//
// New in v3.1:
//   1. Historical opponent pool to reduce "latest-vs-latest only" bias.
//   2. Defensive opening curriculum focused on strong central openings.
//   3. Environment-variable tuning for single-machine hardware saturation.
//   4. Extended JSONL metadata while remaining backward compatible with the
//      existing RL data pipeline.
// =============================================================================

#include "core/MCTS.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

using namespace HexTitan;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Configuration helpers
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
        const int parsed = std::stoi(*raw);
        return std::max(parsed, minValue);
    } catch (...) {
        std::cerr << "[SelfPlay] WARNING: Invalid integer env " << name
                  << "=" << *raw << ", using " << fallback << ".\n";
    }

    return fallback;
}

static float getEnvFloat(const char* name, float fallback,
                         float minValue = 0.0f, float maxValue = 1.0f)
{
    const auto raw = getEnvString(name);
    if (!raw) {
        return fallback;
    }

    try {
        const float parsed = std::stof(*raw);
        return std::clamp(parsed, minValue, maxValue);
    } catch (...) {
        std::cerr << "[SelfPlay] WARNING: Invalid float env " << name
                  << "=" << *raw << ", using " << fallback << ".\n";
    }

    return fallback;
}

static std::string normalisePath(const fs::path& path)
{
    std::error_code ec;
    const fs::path canonical = fs::weakly_canonical(path, ec);
    if (!ec) {
        return canonical.lexically_normal().string();
    }

    const fs::path absolute = fs::absolute(path, ec);
    if (!ec) {
        return absolute.lexically_normal().string();
    }

    return path.lexically_normal().string();
}

// ---------------------------------------------------------------------------
// Runtime configuration
// ---------------------------------------------------------------------------
static const int   kNumGames            = getEnvInt("HEXTITAN_SP_GAMES", 150);
static const int   kSimulationsPerMove  = getEnvInt("HEXTITAN_SP_SIMS", 800);
static const int   kNumThreads          = getEnvInt("HEXTITAN_SP_THREADS", 7);
static const int   kBatchSize           = getEnvInt("HEXTITAN_SP_BATCH", 16);
static const int   kExplorationMoves    = getEnvInt("HEXTITAN_SP_EXPLORE_MOVES", 18);
static const float kExplorationTemp     = getEnvFloat("HEXTITAN_SP_EXPLORE_TEMP", 1.0f);
static const float kExploitationTemp    = getEnvFloat("HEXTITAN_SP_EXPLOIT_TEMP", 0.01f, 0.001f, 1.0f);

// Mix ratios: mirror remains the leftover probability after pool/curriculum.
static const float kOpponentPoolRatio   = getEnvFloat("HEXTITAN_SP_POOL_RATIO", 0.20f);
static const float kCurriculumRatio     = getEnvFloat("HEXTITAN_SP_CURRIC_RATIO", 0.25f);
static const float kPrimaryDefenderBias = getEnvFloat("HEXTITAN_SP_DEFENDER_BIAS", 0.80f);
static const int   kRecentPoolKeep      = getEnvInt("HEXTITAN_SP_POOL_KEEP", 6);

// ---------------------------------------------------------------------------
// Model / curriculum definitions
// ---------------------------------------------------------------------------
struct LoadedModel {
    std::string label;
    std::string path;
    std::unique_ptr<hextitan::NeuralNet> net;
};

struct OpeningPreset {
    std::string name;
    std::vector<int> moves;
};

struct GamePlan {
    std::string mode = "mirror";
    std::vector<int> openingMoves;
    std::string openingName = "none";

    hextitan::NeuralNet* redNet = nullptr;
    hextitan::NeuralNet* blueNet = nullptr;
    std::string redLabel = "primary";
    std::string blueLabel = "primary";
    int primaryPlayer = 0; // 0 = both, 1 = red, 2 = blue
};

static const std::vector<OpeningPreset> kDefensiveOpenings = {
    {"tengen", {60}},
    {"north_of_center", {49}},
    {"north_east_of_center", {50}},
    {"west_of_center", {59}},
    {"east_of_center", {61}},
    {"south_west_of_center", {70}},
    {"south_of_center", {71}},
};

static std::vector<std::string> candidatePrimaryModelPaths()
{
    return {
        "hextitan_v2_rl.onnx",
        "../../Training/models/hextitan_v2_rl.onnx",
        "../../../Training/models/hextitan_v2_rl.onnx",
        "D:/Dev/Code/HexTitan/Training/models/hextitan_v2_rl.onnx",
    };
}

static std::vector<std::string> candidateOpponentPoolDirs()
{
    return {
        "opponent_pool",
        "../../Training/models/opponent_pool",
        "../../../Training/models/opponent_pool",
        "D:/Dev/Code/HexTitan/Training/models/opponent_pool",
    };
}

static std::string findFirstExistingPath(const std::vector<std::string>& candidates)
{
    for (const auto& path : candidates) {
        if (fs::exists(path)) {
            return path;
        }
    }
    return {};
}

static std::vector<std::string> findOpponentModelPaths(const std::string& primaryModelPath)
{
    std::vector<std::string> discovered;
    std::set<std::string> seen;

    const std::string primaryNormalised = normalisePath(primaryModelPath);

    for (const auto& dirCandidate : candidateOpponentPoolDirs()) {
        if (!fs::exists(dirCandidate) || !fs::is_directory(dirCandidate)) {
            continue;
        }

        std::vector<fs::directory_entry> entries;
        for (const auto& entry : fs::directory_iterator(dirCandidate)) {
            if (entry.is_regular_file() && entry.path().extension() == ".onnx") {
                entries.push_back(entry);
            }
        }

        std::sort(entries.begin(), entries.end(),
            [](const fs::directory_entry& lhs, const fs::directory_entry& rhs) {
                std::error_code ec1;
                std::error_code ec2;
                const auto lt = fs::last_write_time(lhs.path(), ec1);
                const auto rt = fs::last_write_time(rhs.path(), ec2);
                if (ec1 || ec2) {
                    return lhs.path().filename().string() > rhs.path().filename().string();
                }
                return lt > rt;
            });

        for (const auto& entry : entries) {
            const std::string modelPath = normalisePath(entry.path());
            if (modelPath == primaryNormalised) {
                continue;
            }
            if (seen.insert(modelPath).second) {
                discovered.push_back(modelPath);
                if (static_cast<int>(discovered.size()) >= kRecentPoolKeep) {
                    return discovered;
                }
            }
        }
    }

    return discovered;
}

static std::vector<LoadedModel> loadOpponentPool(const std::vector<std::string>& paths)
{
    std::vector<LoadedModel> models;
    models.reserve(paths.size());

    for (size_t i = 0; i < paths.size(); ++i) {
        try {
            auto net = std::make_unique<hextitan::NeuralNet>(paths[i]);
            std::ostringstream label;
            label << "pool_" << std::setw(2) << std::setfill('0') << i
                  << "_" << fs::path(paths[i]).stem().string();
            models.push_back(LoadedModel{label.str(), paths[i], std::move(net)});
            std::cout << "[SelfPlay] Loaded opponent pool model: "
                      << models.back().label << "\n";
        } catch (const std::exception& e) {
            std::cerr << "[SelfPlay] WARNING: Failed to load opponent model "
                      << paths[i] << ": " << e.what() << "\n";
        }
    }

    return models;
}

static void writeGameJsonl(
    std::ofstream& out,
    int gameId,
    int winner,
    const GamePlan& plan,
    const std::vector<int>& moves,
    const std::vector<std::vector<float>>& policies)
{
    out << "{\"game_id\":" << gameId
        << ",\"winner\":" << winner
        << ",\"game_mode\":\"" << plan.mode << "\""
        << ",\"opening_name\":\"" << plan.openingName << "\""
        << ",\"primary_player\":" << plan.primaryPlayer
        << ",\"red_model\":\"" << plan.redLabel << "\""
        << ",\"blue_model\":\"" << plan.blueLabel << "\""
        << ",\"opening_moves\":[";

    for (size_t i = 0; i < plan.openingMoves.size(); ++i) {
        if (i > 0) out << ',';
        out << plan.openingMoves[i];
    }

    out << "],\"moves\":[";

    for (size_t i = 0; i < moves.size(); ++i) {
        if (i > 0) out << ',';
        out << moves[i];
    }

    out << "],\"policies\":[";

    out << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < policies.size(); ++i) {
        if (i > 0) out << ',';
        out << '[';
        for (size_t j = 0; j < policies[i].size(); ++j) {
            if (j > 0) out << ',';
            out << policies[i][j];
        }
        out << ']';
    }

    out << "]}\n";
}

static GamePlan buildGamePlan(
    std::mt19937& rng,
    hextitan::NeuralNet* primaryNet,
    const std::vector<LoadedModel>& opponentPool)
{
    GamePlan plan;
    plan.redNet = primaryNet;
    plan.blueNet = primaryNet;

    const float effectivePoolRatio =
        opponentPool.empty() ? 0.0f : std::clamp(kOpponentPoolRatio, 0.0f, 1.0f);
    const float effectiveCurriculumRatio =
        std::clamp(kCurriculumRatio, 0.0f, 1.0f - effectivePoolRatio);

    std::uniform_real_distribution<float> rollDist(0.0f, 1.0f);
    const float roll = rollDist(rng);

    if (!opponentPool.empty() && roll < effectivePoolRatio) {
        std::uniform_int_distribution<size_t> poolDist(0, opponentPool.size() - 1);
        const auto& opponent = opponentPool[poolDist(rng)];
        const bool primaryDefends = (rollDist(rng) < kPrimaryDefenderBias);

        plan.mode = "historical_pool";
        plan.primaryPlayer = primaryDefends ? 2 : 1;

        if (primaryDefends) {
            plan.redNet = opponent.net.get();
            plan.blueNet = primaryNet;
            plan.redLabel = opponent.label;
            plan.blueLabel = "primary";
        } else {
            plan.redNet = primaryNet;
            plan.blueNet = opponent.net.get();
            plan.redLabel = "primary";
            plan.blueLabel = opponent.label;
        }

        return plan;
    }

    if (roll < effectivePoolRatio + effectiveCurriculumRatio) {
        std::uniform_int_distribution<size_t> openingDist(0, kDefensiveOpenings.size() - 1);
        const auto& opening = kDefensiveOpenings[openingDist(rng)];
        plan.mode = "defense_curriculum";
        plan.openingName = opening.name;
        plan.openingMoves = opening.moves;
        plan.primaryPlayer = 0;
    }

    return plan;
}

static void applyOpeningMoves(HexBoard& board, const std::vector<int>& openingMoves)
{
    for (int move : openingMoves) {
        if (!board.isCellEmpty(move)) {
            throw std::runtime_error("[SelfPlay] Invalid curriculum opening: cell already occupied.");
        }
        board.doMove(move);
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
int main()
{
    std::cout << "=========================================================\n"
              << "  HexTitan v3.1 - Self-Play Data Generator\n"
              << "=========================================================\n"
              << "  Games          : " << kNumGames << "\n"
              << "  Sims/move      : " << kSimulationsPerMove << "\n"
              << "  Threads        : " << kNumThreads << "\n"
              << "  Batch size     : " << kBatchSize << "\n"
              << "  Explore moves  : " << kExplorationMoves << "\n"
              << "  Pool ratio     : " << kOpponentPoolRatio << "\n"
              << "  Curriculum     : " << kCurriculumRatio << "\n"
              << "  Defender bias  : " << kPrimaryDefenderBias << "\n"
              << "=========================================================\n\n";

    // -----------------------------------------------------------------
    // Load primary neural network
    // -----------------------------------------------------------------
    const std::string resolvedPath = findFirstExistingPath(candidatePrimaryModelPaths());

    if (resolvedPath.empty()) {
        std::cerr << "[SelfPlay] FATAL: Could not find ONNX model.\n"
                  << "           Searched:\n";
        for (const auto& p : candidatePrimaryModelPaths()) {
            std::cerr << "             - " << p << "\n";
        }
        return 1;
    }

    std::unique_ptr<hextitan::NeuralNet> primaryNet;
    try {
        std::cout << "[SelfPlay] Loading primary model: " << resolvedPath << "\n";
        primaryNet = std::make_unique<hextitan::NeuralNet>(resolvedPath);

        std::vector<float> dummy(hextitan::kInputSize, 0.0f);
        auto sanity = primaryNet->Predict(dummy);
        std::cout << "[SelfPlay] Primary model loaded. CUDA: "
                  << (primaryNet->IsUsingCUDA() ? "Yes" : "No") << "\n";
        std::cout << "[SelfPlay] Sanity value: " << sanity.value << "\n\n";
    } catch (const std::exception& e) {
        std::cerr << "[SelfPlay] FATAL: Primary model load failed: " << e.what() << "\n";
        return 1;
    }

    // -----------------------------------------------------------------
    // Load optional historical opponent pool
    // -----------------------------------------------------------------
    const auto opponentPaths = findOpponentModelPaths(resolvedPath);
    auto opponentPool = loadOpponentPool(opponentPaths);
    std::cout << "[SelfPlay] Opponent pool size: " << opponentPool.size() << "\n\n";

    // -----------------------------------------------------------------
    // Open output file
    // -----------------------------------------------------------------
    std::ofstream outFile("selfplay_data.jsonl", std::ios::app);
    if (!outFile.is_open()) {
        std::cerr << "[SelfPlay] FATAL: Cannot open selfplay_data.jsonl for writing.\n";
        return 1;
    }

    // -----------------------------------------------------------------
    // Self-play loop
    // -----------------------------------------------------------------
    std::mt19937 rng(std::random_device{}());
    int redWins  = 0;
    int blueWins = 0;
    const auto startTime = std::chrono::steady_clock::now();

    for (int gameIdx = 0; gameIdx < kNumGames; ++gameIdx) {
        const auto gameStart = std::chrono::steady_clock::now();

        const GamePlan plan = buildGamePlan(rng, primaryNet.get(), opponentPool);

        HexBoard board;
        std::vector<int> movesHistory;
        std::vector<std::vector<float>> policiesHistory;
        movesHistory.reserve(80);
        policiesHistory.reserve(80);

        try {
            applyOpeningMoves(board, plan.openingMoves);
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }

        int winner = 0;

        while (true) {
            const float temperature = (board.moveCount < kExplorationMoves)
                                          ? kExplorationTemp
                                          : kExploitationTemp;

            hextitan::NeuralNet* activeNet =
                (board.sideToMove == Player::Red) ? plan.redNet : plan.blueNet;

            auto result = MCTS::runSelfPlaySearch(
                board, activeNet, kSimulationsPerMove,
                temperature, kNumThreads, kBatchSize);

            movesHistory.push_back(result.selectedMove);
            policiesHistory.push_back(std::move(result.policyDistribution));

            board.doMove(result.selectedMove);

            const Player lastMover =
                (board.sideToMove == Player::Red) ? Player::Blue : Player::Red;
            if (board.checkWin(lastMover)) {
                winner = (lastMover == Player::Red) ? 1 : 2;
                break;
            }
        }

        if (winner == 1) {
            ++redWins;
        } else {
            ++blueWins;
        }

        writeGameJsonl(outFile, gameIdx, winner, plan, movesHistory, policiesHistory);
        outFile.flush();

        const auto gameEnd = std::chrono::steady_clock::now();
        const auto gameSec = std::chrono::duration_cast<std::chrono::seconds>(
                                 gameEnd - gameStart).count();

        std::cout << "[SelfPlay] Game " << (gameIdx + 1) << "/" << kNumGames
                  << " | Mode: " << plan.mode
                  << " | Opening: " << plan.openingName
                  << " | Winner: " << (winner == 1 ? "Red " : "Blue")
                  << " | Moves: " << (movesHistory.size() + plan.openingMoves.size())
                  << " | Time: " << gameSec << "s"
                  << " | Score: R" << redWins << "-B" << blueWins
                  << "\n";
    }

    outFile.close();

    // -----------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------
    const auto totalTime = std::chrono::steady_clock::now() - startTime;
    const auto totalSec  = std::chrono::duration_cast<std::chrono::seconds>(
                               totalTime).count();

    std::cout << "\n=========================================================\n"
              << "  Self-Play Complete\n"
              << "=========================================================\n"
              << "  Total games : " << kNumGames << "\n"
              << "  Red wins    : " << redWins << " ("
              << (kNumGames > 0 ? redWins * 100 / kNumGames : 0) << "%)\n"
              << "  Blue wins   : " << blueWins << " ("
              << (kNumGames > 0 ? blueWins * 100 / kNumGames : 0) << "%)\n"
              << "  Pool models : " << opponentPool.size() << "\n"
              << "  Total time  : " << totalSec / 60 << "m " << totalSec % 60 << "s\n"
              << "  Output file : selfplay_data.jsonl\n"
              << "=========================================================\n";

    return 0;
}
