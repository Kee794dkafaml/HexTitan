#pragma once
// =============================================================================
// HexTitan - NeuralNet (ONNX Runtime C++ Wrapper)
// Wraps a dual-headed AlphaZero-style model exported to ONNX.
//   Input:  "board_state"    (N, 3, 11, 11)   – batch of N board states
//   Output: "policy_logits"  (N, 121)          – raw logits, softmax applied here
//           "value"          (N, 1)            – tanh value in [-1, 1]
// =============================================================================

#include <onnxruntime_cxx_api.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace hextitan {

// ---- Constants -------------------------------------------------------------
inline constexpr int kBoardSize    = 11;
inline constexpr int kBoardCells   = kBoardSize * kBoardSize;   // 121
inline constexpr int kInputPlanes  = 3;                          // my, opp, color
inline constexpr int kInputSize    = kInputPlanes * kBoardCells; // 363

// ---- Result struct ---------------------------------------------------------
struct NeuralNetOutput {
    std::vector<float> policy;  // 121 probabilities (after softmax)
    float              value;   // scalar in [-1, 1]
};

// ---- NeuralNet class -------------------------------------------------------
class NeuralNet {
public:
    /// Construct from a path to an .onnx model file.
    /// Requires CUDA by default; set HEXTITAN_ALLOW_CPU_FALLBACK=1 to allow CPU.
    explicit NeuralNet(const std::string& modelPath);

    ~NeuralNet() = default;

    // Non-copyable, movable.
    NeuralNet(const NeuralNet&)            = delete;
    NeuralNet& operator=(const NeuralNet&) = delete;
    NeuralNet(NeuralNet&&)                 = default;
    NeuralNet& operator=(NeuralNet&&)      = default;

    /// Run inference on a single board position.
    /// @param inputPlanes  Flat array of size 3*11*11 = 363 floats laid out as
    ///                     [myStones(11x11), oppStones(11x11), colorPlane(11x11)].
    /// @return NeuralNetOutput with softmax-ed policy and value.
    [[nodiscard]] NeuralNetOutput Predict(const std::vector<float>& inputPlanes);

    /// Overload accepting a raw pointer (avoids a copy when the caller already
    /// owns the buffer).
    [[nodiscard]] NeuralNetOutput Predict(const float* inputPlanes, size_t count);

    /// Run batched inference on multiple board positions in a single GPU call.
    /// @param batchInput  Flat vector containing batchSize board tensors.
    ///                    Size must be (batchSize * 3 * 11 * 11).
    /// @return A vector of results, one for each item in the batch.
    [[nodiscard]] std::vector<NeuralNetOutput> PredictBatch(const std::vector<float>& batchInput);

    /// @return true if the session is using the CUDA provider.
    [[nodiscard]] bool IsUsingCUDA() const noexcept { return usingCUDA_; }

private:
    Ort::Env            env_;
    Ort::SessionOptions sessionOptions_;
    Ort::Session        session_{nullptr};

    Ort::AllocatorWithDefaultOptions allocator_;

    bool usingCUDA_ = false;

    // Fixed names that must match the ONNX graph.
    static constexpr const char* kInputName    = "board_state";
    static constexpr const char* kOutputPolicy = "policy_logits";
    static constexpr const char* kOutputValue  = "value";

    // Softmax helper applied per-sample to policy logits.
    static void Softmax(float* data, size_t size);
};

} // namespace hextitan
