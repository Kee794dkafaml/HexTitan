#include "core/HexBoard.hpp"
#include "core/MCTS.hpp"
#include "core/TimeControl.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void fillBoardExcept(HexTitan::HexBoard& board, int emptyCell)
{
    for (int move = 0; move < HexTitan::NUM_CELLS; ++move) {
        if (move == emptyCell) {
            continue;
        }

        if (board.isCellEmpty(move)) {
            board.doMove(move);
        }
    }
}

void fillBoardExcept(HexTitan::HexBoard& board, const std::vector<int>& emptyCells)
{
    for (int move = 0; move < HexTitan::NUM_CELLS; ++move) {
        if (std::find(emptyCells.begin(), emptyCells.end(), move) != emptyCells.end()) {
            continue;
        }

        if (board.isCellEmpty(move)) {
            board.doMove(move);
        }
    }
}

void testOpeningBudgetIsLowerThanMiddlegame()
{
    const HexTitan::TimeControlConfig config{};

    const auto opening = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{0, config.totalMainTimeMs});
    const auto middlegame = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{24, config.totalMainTimeMs});

    expect(opening.budgetMs < middlegame.budgetMs,
           "opening budget should be lower than middlegame budget");
}

void testPanicModeClampsToMinimumThinkTime()
{
    const HexTitan::TimeControlConfig config{};

    const auto decision = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{40, 160000});

    expect(decision.panicMode, "panic mode should trigger when reserve is exhausted");
    expect(decision.budgetMs == config.minThinkMs,
           "panic mode should clamp to the configured minimum think time");
}

void testSafetyWindowStillKeepsMinimumSearchBudget()
{
    const HexTitan::TimeControlConfig config{};

    const auto insideSafetyWindow = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{40, 15000});
    const auto justAboveSafetyWindow = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{40, 16000});

    expect(insideSafetyWindow.budgetMs == config.minThinkMs,
           "entering the safety window should still keep the minimum search budget");
    expect(justAboveSafetyWindow.budgetMs == config.minThinkMs,
           "small amounts above the safety window should not shrink below minimum think time");
}

void testTinyRemainingTimeUsesActualTimeInsteadOfOneMillisecondFallback()
{
    const HexTitan::TimeControlConfig config{};

    const auto decision = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{40, 500});

    expect(decision.budgetMs == 500,
           "tiny remaining time should use the actual remaining time budget");
}

void testClockStateTracksSpentTime()
{
    const HexTitan::TimeControlConfig config{};
    auto clock = HexTitan::TimeControl::makeInitialState(config);

    HexTitan::TimeControl::applySpentTime(clock, 2400, 5000);

    expect(clock.remainingTimeMs == config.totalMainTimeMs - 2400,
           "remaining time should decrease by actual spent time");
    expect(clock.lastSpentMs == 2400, "last spent time should be recorded");
    expect(clock.lastBudgetMs == 5000, "last budget should be recorded");
}

void testProjectedNextBudgetUsesPostHumanMoveCount()
{
    const HexTitan::TimeControlConfig config{};
    const int remainingMs = config.totalMainTimeMs;

    const int projectedBudget = HexTitan::TimeControl::projectNextAiBudgetMs(
        config, 2, remainingMs, true);
    const int expectedBudget = HexTitan::TimeControl::decideTurnBudget(
        config, HexTitan::TurnBudgetRequest{3, remainingMs}).budgetMs;

    expect(projectedBudget == expectedBudget,
           "projected next AI budget should use the post-human move count");
}

void testTimedSearchKeepsCenterOpeningBook()
{
    HexTitan::HexBoard board;
    HexTitan::MCTS::SearchOptions options{};
    options.timeLimitMs = 5000;

    const auto result = HexTitan::MCTS::runTimedSearch(board, nullptr, options);

    expect(result.bestMove == 60, "empty board should still return center opening book move");
    expect(result.simulations == 0, "opening book path should not run simulations");
}

void testTimedSearchReturnsSingleLegalMoveImmediately()
{
    constexpr int kOnlyMove = 17;

    HexTitan::HexBoard board;
    fillBoardExcept(board, kOnlyMove);

    HexTitan::MCTS::SearchOptions options{};
    options.timeLimitMs = 5000;

    const auto result = HexTitan::MCTS::runTimedSearch(board, nullptr, options);

    expect(result.bestMove == kOnlyMove, "single legal move should be returned immediately");
    expect(result.simulations == 0, "single legal move path should not run simulations");
}

void testTimedSearchFallsBackToNearestCenterMoveWhenBudgetIsTooSmall()
{
    HexTitan::HexBoard board;
    fillBoardExcept(board, std::vector<int>{49, 59});

    HexTitan::MCTS::SearchOptions options{};
    options.timeLimitMs = 1;

    const auto result = HexTitan::MCTS::runTimedSearch(board, nullptr, options);

    expect(result.bestMove == 49,
           "low-budget search should fall back to the legal move nearest the center");
    expect(result.usedFallbackMove,
           "low-budget search should report that it used a fallback move");
    expect(result.simulations == 0,
           "low-budget fallback path should not run simulations");
}

void testTimedSearchFallbackBreaksDistanceTiesByLowerCellIndex()
{
    HexTitan::HexBoard board;
    fillBoardExcept(board, std::vector<int>{49, 71});

    HexTitan::MCTS::SearchOptions options{};
    options.timeLimitMs = 1;

    const auto result = HexTitan::MCTS::runTimedSearch(board, nullptr, options);

    expect(result.bestMove == 49,
           "fallback move selection should break equal-distance ties by lower index");
    expect(result.usedFallbackMove,
           "tie-break fallback case should be marked as a fallback move");
}

void testTimedSearchReturnsImmediatelyWhenCancellationIsRequested()
{
    HexTitan::HexBoard board;
    board.doMove(0);

    std::atomic<bool> cancelRequested{true};
    HexTitan::MCTS::SearchOptions options{};
    options.timeLimitMs = 60000;
    options.cancelRequested = &cancelRequested;

    const auto result = HexTitan::MCTS::runTimedSearch(board, nullptr, options);

    expect(result.cancelled,
           "search result should report cancellation when an external cancel flag is set");
    expect(result.usedFallbackMove,
           "cancelled timed search should return via the fallback move path");
    expect(result.bestMove >= 0 && board.isCellEmpty(result.bestMove),
           "cancelled timed search should still return a legal move");
    expect(result.simulations == 0,
           "pre-cancelled timed search should not run any simulations");
}

void testEvaluationSearchReturnsSingleLegalMoveWithoutNoisePath()
{
    constexpr int kOnlyMove = 42;

    HexTitan::HexBoard board;
    fillBoardExcept(board, kOnlyMove);

    const auto result = HexTitan::MCTS::runEvaluationSearch(
        board, nullptr, 400, 4, 8);

    expect(result.selectedMove == kOnlyMove,
           "evaluation search should return the only legal move immediately");
    expect(result.policyDistribution.size() == HexTitan::NUM_CELLS,
           "evaluation search should return a full policy vector");
    expect(result.policyDistribution[kOnlyMove] == 1.0f,
           "single legal move evaluation policy should be deterministic");
}

} // namespace

int main()
{
    using TestCase = void (*)();

    const std::vector<std::pair<std::string, TestCase>> tests = {
        {"opening budget lower than middlegame", testOpeningBudgetIsLowerThanMiddlegame},
        {"panic mode clamps to minimum think time", testPanicModeClampsToMinimumThinkTime},
        {"safety window keeps minimum search budget", testSafetyWindowStillKeepsMinimumSearchBudget},
        {"tiny remaining time uses actual remaining budget", testTinyRemainingTimeUsesActualTimeInsteadOfOneMillisecondFallback},
        {"clock state tracks spent time", testClockStateTracksSpentTime},
        {"projected next budget uses post-human move count", testProjectedNextBudgetUsesPostHumanMoveCount},
        {"timed search keeps center opening book", testTimedSearchKeepsCenterOpeningBook},
        {"timed search returns single legal move", testTimedSearchReturnsSingleLegalMoveImmediately},
        {"timed search falls back when budget is too small", testTimedSearchFallsBackToNearestCenterMoveWhenBudgetIsTooSmall},
        {"timed search fallback breaks ties by lower index", testTimedSearchFallbackBreaksDistanceTiesByLowerCellIndex},
        {"timed search returns immediately when cancellation is requested", testTimedSearchReturnsImmediatelyWhenCancellationIsRequested},
        {"evaluation search returns single legal move", testEvaluationSearchReturnsSingleLegalMoveWithoutNoisePath},
    };

    try {
        for (const auto& [name, test] : tests) {
            test();
            std::cout << "[PASS] " << name << '\n';
        }
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << '\n';
        return 1;
    }

    std::cout << "[PASS] All engine tests\n";
    return 0;
}
