#pragma once

#include "Types.hpp"

#include <algorithm>
#include <cmath>

namespace HexTitan {

enum class TimeControlPhase {
    Opening,
    Middlegame,
    Endgame,
    Panic,
};

struct TimeControlConfig {
    int totalMainTimeMs{1800000};
    int strategicReserveMs{120000};
    int finalSafetyMs{15000};
    int minThinkMs{1500};
    int maxThinkMs{60000};
};

struct TurnBudgetRequest {
    int moveCount{0};
    int remainingTimeMs{0};
};

struct TurnBudgetDecision {
    int budgetMs{0};
    int estimatedOwnTurnsLeft{0};
    int baseMs{0};
    int hardCapMs{0};
    bool panicMode{false};
    TimeControlPhase phase{TimeControlPhase::Opening};
};

struct GameClockState {
    int remainingTimeMs{0};
    int lastBudgetMs{0};
    int lastSpentMs{0};
};

class TimeControl {
public:
    [[nodiscard]] static GameClockState makeInitialState(
        const TimeControlConfig& config) noexcept
    {
        return GameClockState{config.totalMainTimeMs, 0, 0};
    }

    static void reset(GameClockState& state,
                      const TimeControlConfig& config) noexcept
    {
        state = makeInitialState(config);
    }

    [[nodiscard]] static TurnBudgetDecision decideTurnBudget(
        const TimeControlConfig& config,
        const TurnBudgetRequest& request) noexcept
    {
        const int clampedMoveCount =
            std::clamp(request.moveCount, 0, NUM_CELLS);
        const int remainingTimeMs = std::max(0, request.remainingTimeMs);
        const int emptyCells = NUM_CELLS - clampedMoveCount;
        const int estimatedOwnTurnsLeft = std::max(6, (emptyCells + 1) / 2);
        const int reserveWindowMs =
            std::max(0, remainingTimeMs - config.strategicReserveMs);
        const bool panicMode =
            reserveWindowMs < estimatedOwnTurnsLeft * config.minThinkMs;

        TimeControlPhase phase = classifyPhase(clampedMoveCount, emptyCells);
        if (panicMode) {
            phase = TimeControlPhase::Panic;
        }

        const int baseMs = estimatedOwnTurnsLeft > 0
            ? reserveWindowMs / estimatedOwnTurnsLeft
            : reserveWindowMs;
        // finalSafetyMs is a soft reserve: if it would zero out the budget while
        // time still remains, keep a minimal searchable window instead of forcing
        // MCTS into its <=1ms fallback path.
        const int safetyCappedMs = std::min(
            config.maxThinkMs,
            std::max(0, remainingTimeMs - config.finalSafetyMs));
        const bool usingSafetyReserve =
            remainingTimeMs > 0 && safetyCappedMs < config.minThinkMs;
        const int hardCapMs = usingSafetyReserve
            ? std::min(config.maxThinkMs, remainingTimeMs)
            : safetyCappedMs;
        const int effectiveMinMs = std::min(config.minThinkMs, hardCapMs);

        int weightedBudget = config.minThinkMs;
        if (!panicMode) {
            const double weight = phaseWeight(phase);
            weightedBudget =
                static_cast<int>(std::lround(static_cast<double>(baseMs) * weight));
        }

        TurnBudgetDecision decision;
        decision.estimatedOwnTurnsLeft = estimatedOwnTurnsLeft;
        decision.baseMs = baseMs;
        decision.hardCapMs = hardCapMs;
        decision.panicMode = panicMode;
        decision.phase = phase;
        decision.budgetMs = std::clamp(weightedBudget, effectiveMinMs, hardCapMs);
        return decision;
    }

    static void applySpentTime(GameClockState& state,
                               int spentMs,
                               int budgetMs) noexcept
    {
        const int clampedSpentMs = std::max(0, spentMs);
        state.remainingTimeMs = std::max(0, state.remainingTimeMs - clampedSpentMs);
        state.lastSpentMs = clampedSpentMs;
        state.lastBudgetMs = std::max(0, budgetMs);
    }

    [[nodiscard]] static int projectNextAiBudgetMs(
        const TimeControlConfig& config,
        int moveCount,
        int remainingTimeMs,
        bool isHumanTurn) noexcept
    {
        const int projectedMoveCount = std::clamp(
            moveCount + (isHumanTurn ? 1 : 0), 0, NUM_CELLS);

        return decideTurnBudget(
            config,
            TurnBudgetRequest{projectedMoveCount, remainingTimeMs}).budgetMs;
    }

    static void refundSpentTime(GameClockState& state,
                                const TimeControlConfig& config,
                                int spentMs) noexcept
    {
        state.remainingTimeMs = std::min(
            config.totalMainTimeMs,
            state.remainingTimeMs + std::max(0, spentMs));
    }

    [[nodiscard]] static const char* phaseName(TimeControlPhase phase) noexcept
    {
        switch (phase) {
        case TimeControlPhase::Opening:
            return "opening";
        case TimeControlPhase::Middlegame:
            return "middlegame";
        case TimeControlPhase::Endgame:
            return "endgame";
        case TimeControlPhase::Panic:
            return "panic";
        }

        return "unknown";
    }

private:
    [[nodiscard]] static TimeControlPhase classifyPhase(int moveCount,
                                                        int emptyCells) noexcept
    {
        if (moveCount < 12) {
            return TimeControlPhase::Opening;
        }

        if (emptyCells <= 20) {
            return TimeControlPhase::Endgame;
        }

        return TimeControlPhase::Middlegame;
    }

    [[nodiscard]] static double phaseWeight(TimeControlPhase phase) noexcept
    {
        switch (phase) {
        case TimeControlPhase::Opening:
            return 0.75;
        case TimeControlPhase::Middlegame:
            return 1.25;
        case TimeControlPhase::Endgame:
            return 0.90;
        case TimeControlPhase::Panic:
            return 1.0;
        }

        return 1.0;
    }
};

} // namespace HexTitan
