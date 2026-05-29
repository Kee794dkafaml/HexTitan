#pragma once

#include "HexBoard.hpp"
#include "Types.hpp"
#include "../inference/NeuralNet.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <random>
#include <utility>
#include <vector>

namespace HexTitan {

// ---------------------------------------------------------------------------
// MCTSNode – stores edge statistics for AlphaZero-style PUCT search.
//
// Thread-safety: visits, totalValue, and virtualLoss are atomics so that
// multiple search threads can read / update them concurrently.  The
// expandLock mutex serialises child expansion (only one thread expands a
// given node).
//
// Value convention: totalValue / visits gives Q from the perspective of the
// player who *chose* this node (i.e. the parent's side-to-move).  This makes
// the PUCT selection formula straightforward: pick the child that maximises
// Q + U.
// ---------------------------------------------------------------------------

inline constexpr float VIRTUAL_LOSS_PENALTY = 1.0f;

struct MCTSNode {
    int move;                                        // Move that led here (-1 for root)
    MCTSNode* parent;                                // Raw pointer to parent
    std::vector<std::unique_ptr<MCTSNode>> children;
    float prior_probability;                         // P – prior from the policy head
    std::atomic<float> totalValue{0.0f};             // W – accumulated value (chooser perspective)
    std::atomic<int>   visits{0};                    // N – visit count
    std::atomic<int>   virtualLoss{0};               // Active virtual losses on this node
    std::mutex         expandLock;                   // Serialises child expansion

    explicit MCTSNode(int m = -1, MCTSNode* p = nullptr, float prior = 0.0f)
        : move(m), parent(p), prior_probability(prior) {}

    // Non-copyable (mutex + atomics).
    MCTSNode(const MCTSNode&)            = delete;
    MCTSNode& operator=(const MCTSNode&) = delete;

    /// Mean action-value from the chooser's perspective, adjusted for virtual loss.
    [[nodiscard]] double Q() const noexcept {
        const float  currTotal  = totalValue.load(std::memory_order_relaxed);
        const int    currVisits = visits.load(std::memory_order_relaxed);
        const int    currVirt   = virtualLoss.load(std::memory_order_relaxed);
        constexpr double epsilon = 1e-8;
        return (static_cast<double>(currTotal) - currVirt * VIRTUAL_LOSS_PENALTY)
             / (static_cast<double>(currVisits) + currVirt + epsilon);
    }

    /// PUCT score: Q + c_puct * P * sqrt(N_parent) / (1 + N_child).
    [[nodiscard]] double PUCT(double c_puct, int parentVisits) const noexcept {
        const int currVisits = visits.load(std::memory_order_relaxed);
        return Q() + c_puct * static_cast<double>(prior_probability)
                    * std::sqrt(static_cast<double>(parentVisits))
                    / (1.0 + static_cast<double>(currVisits));
    }

    /// Select the child with the highest PUCT score.
    [[nodiscard]] MCTSNode* selectChild(double c_puct) const noexcept {
        MCTSNode* best = nullptr;
        double bestScore = -std::numeric_limits<double>::infinity();
        const int parentN = visits.load(std::memory_order_relaxed);

        for (const auto& child : children) {
            const double score = child->PUCT(c_puct, parentN);
            if (score > bestScore) {
                bestScore = score;
                best = child.get();
            }
        }

        return best;
    }

    /// Apply virtual loss before descending into this node's subtree.
    void applyVirtualLoss() noexcept {
        virtualLoss.fetch_add(1, std::memory_order_relaxed);
        visits.fetch_add(1, std::memory_order_relaxed);
    }

    /// Revert virtual loss after backpropagation completes.
    void revertVirtualLoss() noexcept {
        virtualLoss.fetch_sub(1, std::memory_order_relaxed);
        visits.fetch_sub(1, std::memory_order_relaxed);
    }

    /// Atomically update statistics during backpropagation.
    void update(float value) noexcept {
        visits.fetch_add(1, std::memory_order_relaxed);
        // atomic<float>::fetch_add is supported in C++20 / MSVC.
        totalValue.fetch_add(value, std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// BatchService – collects NN evaluation requests from worker threads and
// dispatches them as batched GPU inference calls via NeuralNet::PredictBatch.
//
// One server (main thread) drains the queue; N worker threads submit requests
// and block until their result is ready.
// ---------------------------------------------------------------------------
class BatchService {
    struct Request {
        std::vector<float> tensor;
        std::promise<hextitan::NeuralNetOutput> promise;
    };

    hextitan::NeuralNet*    net_;
    std::queue<Request>     queue_;
    std::mutex              mutex_;
    std::condition_variable cv_;

public:
    struct ServeResult {
        bool earlyTerminated{false};
        bool cancelled{false};
    };

    explicit BatchService(hextitan::NeuralNet* net) : net_(net) {}

    /// Called by worker threads.  Submits a board tensor for evaluation and
    /// blocks until the server thread batches it and returns the result.
    [[nodiscard]] hextitan::NeuralNetOutput request(
            const std::vector<float>& tensor) {
        std::promise<hextitan::NeuralNetOutput> prom;
        auto future = prom.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push(Request{tensor, std::move(prom)});
        }
        cv_.notify_one();
        return future.get();
    }

    /// Wake the server loop (e.g. when a worker exits).
    void notify() { cv_.notify_one(); }

    /// Runs on the main thread.  Collects requests into batches, dispatches
    /// them to the GPU, and manages the search time limit.  Also performs
    /// adaptive early termination when the best move is statistically obvious.
    /// Exits once all workers have finished and the queue is fully drained.
    [[nodiscard]] ServeResult serve(size_t maxBatchSize,
                                    std::chrono::steady_clock::time_point deadline,
                                    std::atomic<bool>& searchDone,
                                    const std::atomic<int>& activeWorkers,
                                    const MCTSNode* root,
                                    const std::atomic<bool>* cancelRequested = nullptr,
                                    bool enableEarlyTermination = true)
    {
        ServeResult result;
        constexpr auto kTimeout = std::chrono::milliseconds(1);
        auto lastEarlyCheck = std::chrono::steady_clock::now();

        while (true) {
            if (!searchDone.load(std::memory_order_relaxed) &&
                cancelRequested != nullptr &&
                cancelRequested->load(std::memory_order_relaxed)) {
                result.cancelled = true;
                searchDone.store(true, std::memory_order_release);
            }

            // -- Check time limit -----------------------------------------
            if (!searchDone.load(std::memory_order_relaxed) &&
                std::chrono::steady_clock::now() >= deadline) {
                searchDone.store(true, std::memory_order_release);
            }

            // -- Adaptive early termination (every ~100ms) ----------------
            if (enableEarlyTermination &&
                !searchDone.load(std::memory_order_relaxed)) {
                const auto now = std::chrono::steady_clock::now();
                if (now - lastEarlyCheck >= std::chrono::milliseconds(100)) {
                    lastEarlyCheck = now;
                    if (shouldTerminateEarly(root)) {
                        result.earlyTerminated = true;
                        searchDone.store(true, std::memory_order_release);
                    }
                }
            }

            // -- Collect requests (wait up to kTimeout) -------------------
            std::vector<Request> batch;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait_for(lock, kTimeout, [&] {
                    return !queue_.empty() ||
                           searchDone.load(std::memory_order_relaxed);
                });
                while (!queue_.empty() && batch.size() < maxBatchSize) {
                    batch.push_back(std::move(queue_.front()));
                    queue_.pop();
                }
            }

            // -- Dispatch batch to GPU ------------------------------------
            if (!batch.empty()) {
                std::vector<float> batchInput;
                batchInput.reserve(batch.size() * hextitan::kInputSize);
                for (auto& req : batch) {
                    batchInput.insert(batchInput.end(),
                                     req.tensor.begin(), req.tensor.end());
                }

                auto results = net_->PredictBatch(batchInput);

                for (size_t i = 0; i < batch.size(); ++i) {
                    batch[i].promise.set_value(std::move(results[i]));
                }
            }

            // -- Exit when search is complete and everything is drained ---
            if (searchDone.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (queue_.empty() &&
                    activeWorkers.load(std::memory_order_acquire) == 0) {
                    break;
                }
            }
        }

        return result;
    }

    /// Self-play variant of serve(): terminates based on simulation count
    /// instead of a wall-clock deadline, with no early termination logic.
    void serveSelfPlay(size_t maxBatchSize,
                       std::atomic<bool>& searchDone,
                       const std::atomic<int>& activeWorkers,
                       const std::atomic<int>& totalSimulations,
                       int targetSimulations)
    {
        constexpr auto kTimeout = std::chrono::milliseconds(1);

        while (true) {
            // -- Check simulation target ------------------------------------
            if (!searchDone.load(std::memory_order_relaxed) &&
                totalSimulations.load(std::memory_order_relaxed) >= targetSimulations) {
                searchDone.store(true, std::memory_order_release);
            }

            // -- Collect requests (wait up to kTimeout) ---------------------
            std::vector<Request> batch;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait_for(lock, kTimeout, [&] {
                    return !queue_.empty() ||
                           searchDone.load(std::memory_order_relaxed);
                });
                while (!queue_.empty() && batch.size() < maxBatchSize) {
                    batch.push_back(std::move(queue_.front()));
                    queue_.pop();
                }
            }

            // -- Dispatch batch to GPU --------------------------------------
            if (!batch.empty()) {
                std::vector<float> batchInput;
                batchInput.reserve(batch.size() * hextitan::kInputSize);
                for (auto& req : batch) {
                    batchInput.insert(batchInput.end(),
                                     req.tensor.begin(), req.tensor.end());
                }

                auto results = net_->PredictBatch(batchInput);

                for (size_t i = 0; i < batch.size(); ++i) {
                    batch[i].promise.set_value(std::move(results[i]));
                }
            }

            // -- Exit when search is complete and everything is drained -----
            if (searchDone.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (queue_.empty() &&
                    activeWorkers.load(std::memory_order_acquire) == 0) {
                    break;
                }
            }
        }
    }

private:
    /// Check whether the search can be terminated early.
    [[nodiscard]] static bool shouldTerminateEarly(const MCTSNode* root) {
        const int rootVisits = root->visits.load(std::memory_order_relaxed);

        // Condition A: Winner found – root Q clearly indicates win or loss.
        if (rootVisits > 1000) {
            const double rootQ = root->Q();
            if (rootQ > 0.99 || rootQ < -0.99) return true;
        }

        // Condition B: Forced move – best child dominates the second best.
        if (rootVisits > 3000 && root->children.size() >= 2) {
            int bestVisits   = -1;
            int secondVisits = -1;
            for (const auto& child : root->children) {
                const int v = child->visits.load(std::memory_order_relaxed);
                if (v > bestVisits) {
                    secondVisits = bestVisits;
                    bestVisits   = v;
                } else if (v > secondVisits) {
                    secondVisits = v;
                }
            }
            if (secondVisits > 0 && bestVisits > secondVisits * 4) return true;
        }

        return false;
    }
};

// ---------------------------------------------------------------------------
// MCTS – Parallel AlphaZero-style Monte-Carlo Tree Search with GPU batching.
//
// Worker threads run select / evaluate / expand / backprop loops.  Instead of
// calling the neural network directly, they submit requests to a BatchService
// which the main thread drains in batches for efficient GPU utilisation.
// Virtual loss on the tree nodes encourages threads to explore distinct paths.
// ---------------------------------------------------------------------------
class MCTS {
public:
    MCTS() = delete;

    static constexpr double C_PUCT = 1.5;

    struct SearchOptions {
        int timeLimitMs{14500};
        int numThreads{6};
        int batchSize{8};
        const std::atomic<bool>* cancelRequested{nullptr};
        bool enableEarlyTermination{true};
    };

    struct TimedSearchResult {
        int bestMove{-1};
        int elapsedMs{0};
        int simulations{0};
        bool earlyTerminated{false};
        bool cancelled{false};
        bool usedFallbackMove{false};
        int bestChildVisits{0};
        int secondChildVisits{0};
        double bestChildQ{0.0};
    };

    [[nodiscard]] static int selectFallbackMove(const HexBoard& state) noexcept {
        constexpr int kCenter = BOARD_SIZE / 2;

        int bestMove = -1;
        int bestDistance = std::numeric_limits<int>::max();

        for (int move = 0; move < NUM_CELLS; ++move) {
            if (!state.isCellEmpty(move)) {
                continue;
            }

            const int row = move / BOARD_SIZE;
            const int col = move % BOARD_SIZE;
            const int distance = (row - kCenter) * (row - kCenter)
                               + (col - kCenter) * (col - kCenter);

            if (distance < bestDistance ||
                (distance == bestDistance && move < bestMove)) {
                bestDistance = distance;
                bestMove = move;
            }
        }

        return bestMove;
    }

    /// Run parallel MCTS for `timeLimitMs` milliseconds and return the
    /// most-visited root move.
    [[nodiscard]] static TimedSearchResult runTimedSearch(
            const HexBoard& rootState,
            hextitan::NeuralNet* net,
            const SearchOptions& options = {})
    {
        const auto searchStart = std::chrono::steady_clock::now();

        if (options.cancelRequested != nullptr &&
            options.cancelRequested->load(std::memory_order_relaxed)) {
            TimedSearchResult result;
            result.bestMove = selectFallbackMove(rootState);
            result.cancelled = true;
            result.usedFallbackMove = result.bestMove >= 0;
            result.elapsedMs = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - searchStart).count());
            return result;
        }

        // Opening book: play center on an empty board.
        if (rootState.moveCount == 0) {
            TimedSearchResult result;
            result.bestMove = 60;
            return result;
        }

        const int onlyLegalMove = findOnlyLegalMove(rootState);
        if (onlyLegalMove >= 0) {
            TimedSearchResult result;
            result.bestMove = onlyLegalMove;
            return result;
        }

        if (options.timeLimitMs <= 1 || options.numThreads <= 0) {
            TimedSearchResult result;
            result.bestMove = selectFallbackMove(rootState);
            result.usedFallbackMove = result.bestMove >= 0;
            result.elapsedMs = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - searchStart).count());
            return result;
        }

        assert(net != nullptr);

        auto root = std::make_unique<MCTSNode>();
        BatchService batchService(net);

        std::atomic<bool> searchDone{false};
        std::atomic<int>  activeWorkers{options.numThreads};
        std::atomic<int>  totalSimulations{0};

        const auto deadline = searchStart
                            + std::chrono::milliseconds(options.timeLimitMs);

        // -- Launch worker threads ----------------------------------------
        std::vector<std::thread> workers;
        workers.reserve(options.numThreads);

        for (int t = 0; t < options.numThreads; ++t) {
            workers.emplace_back([&, rootPtr = root.get()]() {
                workerLoop(rootPtr, rootState, batchService,
                           searchDone, totalSimulations,
                           options.cancelRequested);
                activeWorkers.fetch_sub(1, std::memory_order_release);
                batchService.notify();
            });
        }

        // -- Main thread: run the batch server ----------------------------
        const auto serveResult = batchService.serve(
            static_cast<size_t>(options.batchSize), deadline,
            searchDone, activeWorkers, root.get(),
            options.cancelRequested,
            options.enableEarlyTermination);

        // -- Join all worker threads --------------------------------------
        for (auto& w : workers) w.join();

        TimedSearchResult result;
        result.simulations = totalSimulations.load(std::memory_order_relaxed);
        result.bestMove = selectMostVisitedMove(root.get());
        if (result.bestMove < 0) {
            result.bestMove = selectFallbackMove(rootState);
            result.usedFallbackMove = result.bestMove >= 0;
        }
        result.earlyTerminated = serveResult.earlyTerminated;
        result.cancelled = serveResult.cancelled
            || (options.cancelRequested != nullptr
                && options.cancelRequested->load(std::memory_order_relaxed));
        result.elapsedMs = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - searchStart).count());
        populateRootSummary(root.get(), result);

        return result;
    }

    /// Run parallel MCTS for `timeLimitMs` milliseconds and return the
    /// most-visited root move.
    [[nodiscard]] static int getBestMove(const HexBoard& rootState,
                                         hextitan::NeuralNet* net,
                                         int timeLimitMs = 14500,
                                         int numThreads = 6,
                                         int batchSize = 8)
    {
        SearchOptions options;
        options.timeLimitMs = timeLimitMs;
        options.numThreads = numThreads;
        options.batchSize = batchSize;

        const auto result = runTimedSearch(rootState, net, options);
        printSearchStats(result, timeLimitMs, numThreads);

        return result.bestMove;
    }

    // -----------------------------------------------------------------
    // Self-Play Search – fixed simulation count, Dirichlet noise, and
    // temperature-based move selection for training data generation.
    // -----------------------------------------------------------------

    /// Result of a self-play search: selected move + full policy distribution.
    struct SearchResult {
        int selectedMove;
        std::vector<float> policyDistribution;  // Size 121, sums to 1.0
    };

    [[nodiscard]] static SearchResult runSelfPlaySearch(
            const HexBoard& rootState,
            hextitan::NeuralNet* net,
            int simulations = 800,
            float temperature = 1.0f,
            int numThreads = 6,
            int batchSize = 8)
    {
        return runFixedSimulationSearch(
            rootState, net, simulations, temperature, numThreads, batchSize,
            true, true);
    }

    [[nodiscard]] static SearchResult runEvaluationSearch(
            const HexBoard& rootState,
            hextitan::NeuralNet* net,
            int simulations = 400,
            int numThreads = 6,
            int batchSize = 8)
    {
        return runFixedSimulationSearch(
            rootState, net, simulations, 0.01f, numThreads, batchSize,
            false, false);
    }

private:
    [[nodiscard]] static SearchResult makeForcedMoveResult(int move)
    {
        SearchResult result;
        result.selectedMove = move;
        result.policyDistribution.assign(NUM_CELLS, 0.0f);
        if (move >= 0 && move < NUM_CELLS) {
            result.policyDistribution[move] = 1.0f;
        }
        return result;
    }

    [[nodiscard]] static SearchResult runFixedSimulationSearch(
            const HexBoard& rootState,
            hextitan::NeuralNet* net,
            int simulations,
            float temperature,
            int numThreads,
            int batchSize,
            bool addDirichletNoise,
            bool sampleWithTemperature)
    {
        const int onlyLegalMove = findOnlyLegalMove(rootState);
        if (onlyLegalMove >= 0) {
            return makeForcedMoveResult(onlyLegalMove);
        }

        assert(net != nullptr);
        auto root = std::make_unique<MCTSNode>();
        std::mt19937 rng(std::random_device{}());

        // -- 1. Pre-expand root and optionally apply Dirichlet noise -------
        {
            std::vector<float> tensorBuffer;
            tensorBuffer.reserve(3 * NUM_CELLS);
            rootState.getCanonicalTensor(tensorBuffer);
            auto rootOutput = net->Predict(tensorBuffer);

            expandChildren(root.get(), rootState, rootOutput);

            const size_t numChildren = root->children.size();
            if (addDirichletNoise && numChildren > 0) {
                constexpr float alpha   = 0.3f;
                constexpr float epsilon = 0.25f;

                std::gamma_distribution<float> gamma(alpha, 1.0f);
                std::vector<float> noise(numChildren);
                float noiseSum = 0.0f;
                for (size_t i = 0; i < numChildren; ++i) {
                    noise[i] = gamma(rng);
                    noiseSum += noise[i];
                }
                if (noiseSum > 1e-8f) {
                    for (auto& n : noise) n /= noiseSum;
                }

                for (size_t i = 0; i < numChildren; ++i) {
                    root->children[i]->prior_probability =
                        (1.0f - epsilon) * root->children[i]->prior_probability
                        + epsilon * noise[i];
                }
            }
        }

        // -- 2. Run parallel MCTS with fixed simulation budget ------------
        BatchService batchService(net);
        std::atomic<bool> searchDone{false};
        std::atomic<int>  activeWorkers{numThreads};
        std::atomic<int>  totalSimulations{0};

        std::vector<std::thread> workers;
        workers.reserve(numThreads);
        for (int t = 0; t < numThreads; ++t) {
            workers.emplace_back([&, rootPtr = root.get()]() {
                workerLoop(rootPtr, rootState, batchService,
                           searchDone, totalSimulations, nullptr);
                activeWorkers.fetch_sub(1, std::memory_order_release);
                batchService.notify();
            });
        }

        batchService.serveSelfPlay(
            static_cast<size_t>(batchSize), searchDone,
            activeWorkers, totalSimulations, simulations);

        for (auto& w : workers) w.join();

        // -- 3. Build policy distribution and select move -----------------
        SearchResult result;
        result.policyDistribution.assign(NUM_CELLS, 0.0f);

        if (root->children.empty()) {
            result.selectedMove = -1;
            return result;
        }

        if (sampleWithTemperature && temperature > 0.1f) {
            // Temperature sampling: Prob(a) = N(a)^(1/tau) / sum(N(b)^(1/tau))
            const float invTemp = 1.0f / temperature;
            std::vector<float> weights;
            weights.reserve(root->children.size());

            for (const auto& child : root->children) {
                const int n = child->visits.load(std::memory_order_relaxed);
                weights.push_back(
                    std::pow(static_cast<float>(std::max(n, 0)), invTemp));
            }

            float weightSum = 0.0f;
            for (float w : weights) weightSum += w;

            if (weightSum > 1e-8f) {
                for (size_t i = 0; i < root->children.size(); ++i) {
                    result.policyDistribution[root->children[i]->move] =
                        weights[i] / weightSum;
                }
            }

            std::discrete_distribution<int> dist(weights.begin(), weights.end());
            const int idx = dist(rng);
            result.selectedMove = root->children[idx]->move;
        } else {
            // Greedy: select move with most visits, record proportional policy.
            int bestIdx   = 0;
            int maxVisits = -1;
            int sumVisits = 0;

            for (size_t i = 0; i < root->children.size(); ++i) {
                const int v = root->children[i]->visits.load(
                                  std::memory_order_relaxed);
                sumVisits += v;
                if (v > maxVisits) {
                    maxVisits = v;
                    bestIdx   = static_cast<int>(i);
                }
            }

            result.selectedMove = root->children[bestIdx]->move;

            if (sumVisits > 0) {
                for (size_t i = 0; i < root->children.size(); ++i) {
                    const int v = root->children[i]->visits.load(
                                      std::memory_order_relaxed);
                    result.policyDistribution[root->children[i]->move] =
                        static_cast<float>(v) / static_cast<float>(sumVisits);
                }
            }
        }

        return result;
    }

    // ------------------------------------------------------------------
    // workerLoop – one search thread's main loop.
    // Each iteration performs one full simulation: select → evaluate →
    // expand → backpropagate.
    // ------------------------------------------------------------------
    static void workerLoop(MCTSNode* root,
                           const HexBoard& rootState,
                           BatchService& batchService,
                           std::atomic<bool>& searchDone,
                           std::atomic<int>& totalSimulations,
                           const std::atomic<bool>* cancelRequested)
    {
        std::vector<float> tensorBuffer;
        tensorBuffer.reserve(3 * NUM_CELLS);

        while (!searchDone.load(std::memory_order_relaxed)) {
            if (cancelRequested != nullptr &&
                cancelRequested->load(std::memory_order_relaxed)) {
                searchDone.store(true, std::memory_order_release);
                break;
            }

            HexBoard state = rootState;
            MCTSNode* node = root;
            std::vector<MCTSNode*> path;

            // ---- 1. SELECTION ------------------------------------------------
            // Traverse the tree using PUCT until a leaf is reached.
            // The expandLock is held briefly at each level to safely read
            // the children vector.  Virtual loss is applied to each selected
            // child to discourage other threads from choosing the same path.
            while (true) {
                MCTSNode* child = nullptr;
                {
                    std::lock_guard<std::mutex> lock(node->expandLock);
                    if (!node->children.empty()) {
                        child = node->selectChild(C_PUCT);
                    }
                }
                if (!child) break;

                child->applyVirtualLoss();
                path.push_back(child);
                state.doMove(child->move);
                node = child;
            }

            // ---- 2. EVALUATION & EXPANSION -----------------------------------
            float value;
            const Player lastMover =
                (state.sideToMove == Player::Red) ? Player::Blue : Player::Red;

            if (state.checkWin(lastMover)) {
                // Terminal: the side that just moved won → current player lost.
                value = -1.0f;
            } else {
                // Non-terminal leaf: submit to batch service for NN evaluation.
                state.getCanonicalTensor(tensorBuffer);
                auto result = batchService.request(tensorBuffer);

                // Expand children under the lock (first thread to arrive wins).
                {
                    std::lock_guard<std::mutex> lock(node->expandLock);
                    if (node->children.empty()) {
                        expandChildren(node, state, result);
                    }
                }

                value = result.value;
            }

            // ---- 3. BACKPROPAGATION ------------------------------------------
            backpropagate(node, value);

            // ---- 4. REVERT VIRTUAL LOSSES ------------------------------------
            for (auto* n : path) {
                n->revertVirtualLoss();
            }

            totalSimulations.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // ------------------------------------------------------------------
    // expandChildren – use the NN policy head to create child nodes with
    // priors for every legal move.
    // ------------------------------------------------------------------
    static void expandChildren(MCTSNode* node,
                               const HexBoard& state,
                               const hextitan::NeuralNetOutput& result)
    {
        const bool isBlue = (state.sideToMove == Player::Blue);

        // Collect legal moves with their policy probabilities.
        // When Blue is to move the board was transposed, so the NN policy
        // indices are in transposed coordinates and must be mapped back.
        float sumLegalProbs = 0.0f;
        std::vector<std::pair<int, float>> legalMoves;

        for (int policyIdx = 0; policyIdx < NUM_CELLS; ++policyIdx) {
            int boardIdx;
            if (isBlue) {
                // Reverse transpose: policy (tRow, tCol) → board (tCol, tRow).
                const int tRow = policyIdx / BOARD_SIZE;
                const int tCol = policyIdx % BOARD_SIZE;
                boardIdx = tCol * BOARD_SIZE + tRow;
            } else {
                boardIdx = policyIdx;
            }

            if (state.isCellEmpty(boardIdx)) {
                const float prob = result.policy[policyIdx];
                legalMoves.push_back({boardIdx, prob});
                sumLegalProbs += prob;
            }
        }

        // Re-normalise probabilities over legal moves only.
        if (sumLegalProbs > 1e-8f) {
            for (auto& [move, prob] : legalMoves) {
                prob /= sumLegalProbs;
            }
        } else {
            // Fallback: uniform distribution.
            const float uniform = 1.0f / static_cast<float>(legalMoves.size());
            for (auto& [move, prob] : legalMoves) {
                prob = uniform;
            }
        }

        // Create child nodes with policy priors.
        node->children.reserve(legalMoves.size());
        for (const auto& [move, prob] : legalMoves) {
            node->children.push_back(
                std::make_unique<MCTSNode>(move, node, prob));
        }
    }

    // ------------------------------------------------------------------
    // backpropagate – propagate the leaf value up to the root, flipping
    // the sign at every level (zero-sum, alternating players).
    // ------------------------------------------------------------------
    static void backpropagate(MCTSNode* node, float leafValue) {
        // leafValue is from the leaf's current-player perspective.
        // Each node stores value from its chooser's (parent's STM) perspective,
        // so negate once before the first update.
        float value = -leafValue;

        while (node != nullptr) {
            node->update(value);
            value = -value;
            node = node->parent;
        }
    }

    // ------------------------------------------------------------------
    // selectMostVisitedMove – robust child selection at the root.
    // ------------------------------------------------------------------
    [[nodiscard]] static int selectMostVisitedMove(const MCTSNode* root) noexcept {
        int bestMove   = -1;
        int mostVisits = -1;

        for (const auto& child : root->children) {
            const int v = child->visits.load(std::memory_order_relaxed);
            if (v > mostVisits) {
                mostVisits = v;
                bestMove   = child->move;
            }
        }

        return bestMove;
    }

    static void populateRootSummary(const MCTSNode* root,
                                    TimedSearchResult& result) noexcept
    {
        const MCTSNode* bestChild = nullptr;
        int bestVisits = -1;
        int secondVisits = -1;

        for (const auto& child : root->children) {
            const int visits = child->visits.load(std::memory_order_relaxed);
            if (visits > bestVisits) {
                secondVisits = bestVisits;
                bestVisits = visits;
                bestChild = child.get();
            } else if (visits > secondVisits) {
                secondVisits = visits;
            }
        }

        result.bestChildVisits = std::max(0, bestVisits);
        result.secondChildVisits = std::max(0, secondVisits);
        result.bestChildQ = bestChild != nullptr ? bestChild->Q() : 0.0;
    }

    [[nodiscard]] static int findOnlyLegalMove(const HexBoard& state) noexcept {
        int onlyLegalMove = -1;

        for (int move = 0; move < NUM_CELLS; ++move) {
            if (!state.isCellEmpty(move)) {
                continue;
            }

            if (onlyLegalMove >= 0) {
                return -1;
            }

            onlyLegalMove = move;
        }

        return onlyLegalMove;
    }

    // ------------------------------------------------------------------
    // printSearchStats – dump post-search diagnostics to stdout.
    // ------------------------------------------------------------------
    static void printSearchStats(const TimedSearchResult& result,
                                 int timeLimitMs,
                                 int numThreads)
    {
        std::cout << "--------------------------------------------------\n";
        std::cout << "[MCTS] Sims: " << result.simulations
                  << " | Time: " << timeLimitMs << "ms"
                  << " | Threads: " << numThreads << "\n";
        if (result.bestMove >= 0) {
            std::cout << std::fixed << std::setprecision(3);
            std::cout << "[MCTS] Best Move: " << result.bestMove
                      << " (Visits: " << result.bestChildVisits
                      << ", Q: " << result.bestChildQ
                      << ", Cancelled: "
                      << (result.cancelled ? "Yes" : "No")
                      << ", EarlyStop: "
                      << (result.earlyTerminated ? "Yes" : "No")
                      << ", Fallback: "
                      << (result.usedFallbackMove ? "Yes" : "No")
                      << ")\n";
        }

        std::cout << "--------------------------------------------------" << std::endl;
    }
};

} // namespace HexTitan
