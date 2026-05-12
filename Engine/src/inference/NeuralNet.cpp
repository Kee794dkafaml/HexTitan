// =============================================================================
// HexTitan - NeuralNet (ONNX Runtime C++ Wrapper)
// =============================================================================

#include "NeuralNet.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace hextitan {

namespace {

void configureBaseOptions(Ort::SessionOptions& options) {
    options.SetIntraOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
}

bool allowCpuFallback() {
#ifdef _WIN32
    char* value = nullptr;
    size_t valueSize = 0;
    if (_dupenv_s(&value, &valueSize, "HEXTITAN_ALLOW_CPU_FALLBACK") != 0 || !value) {
        return false;
    }

    const bool allowed = std::string(value) == "1";
    std::free(value);
    return allowed;
#else
    const char* raw = std::getenv("HEXTITAN_ALLOW_CPU_FALLBACK");
    return raw && std::string(raw) == "1";
#endif
}

Ort::Session createSession(
        Ort::Env& env,
        const std::string& modelPath,
        Ort::SessionOptions& options) {
#ifdef _WIN32
    const std::wstring wpath(modelPath.begin(), modelPath.end());
    return Ort::Session(env, wpath.c_str(), options);
#else
    return Ort::Session(env, modelPath.c_str(), options);
#endif
}

} // namespace

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
NeuralNet::NeuralNet(const std::string& modelPath)
    : env_(ORT_LOGGING_LEVEL_WARNING, "HexTitan") {

    configureBaseOptions(sessionOptions_);
    const bool cpuFallbackAllowed = allowCpuFallback();

    // --- Try CUDA first ---------------------------------------------------
    try {
        OrtCUDAProviderOptions cudaOpts{};
        cudaOpts.device_id = 0;
        sessionOptions_.AppendExecutionProvider_CUDA(cudaOpts);
        usingCUDA_ = true;
        std::cout << "[NeuralNet] CUDA execution provider enabled.\n";
    } catch (const Ort::Exception& e) {
        if (!cpuFallbackAllowed) {
            throw std::runtime_error(
                std::string("[NeuralNet] CUDA provider unavailable and CPU fallback is disabled: ") +
                e.what() +
                ". Fix the CUDA/cuDNN/ONNX Runtime GPU dependency versions, or set "
                "HEXTITAN_ALLOW_CPU_FALLBACK=1 for diagnostics only.");
        }

        std::cerr << "[NeuralNet] CUDA provider unavailable (" << e.what()
                  << "). Falling back to CPU.\n";
        usingCUDA_ = false;
        // Reset session options to remove the failed provider.
        sessionOptions_ = Ort::SessionOptions{};
        configureBaseOptions(sessionOptions_);
    }

    // --- Create session --------------------------------------------------
    try {
        session_ = createSession(env_, modelPath, sessionOptions_);
    } catch (const Ort::Exception& e) {
        if (!usingCUDA_) {
            throw;
        }

        if (!cpuFallbackAllowed) {
            throw std::runtime_error(
                std::string("[NeuralNet] CUDA session creation failed and CPU fallback is disabled: ") +
                e.what() +
                ". Fix the CUDA/cuDNN/ONNX Runtime GPU dependency versions, or set "
                "HEXTITAN_ALLOW_CPU_FALLBACK=1 for diagnostics only.");
        }

        std::cerr << "[NeuralNet] CUDA session creation failed (" << e.what()
                  << "). Retrying with CPU provider.\n";
        usingCUDA_ = false;
        sessionOptions_ = Ort::SessionOptions{};
        configureBaseOptions(sessionOptions_);
        session_ = createSession(env_, modelPath, sessionOptions_);
    }

    // --- Sanity-check the model ------------------------------------------
    const size_t numInputs  = session_.GetInputCount();
    const size_t numOutputs = session_.GetOutputCount();

    if (numInputs != 1 || numOutputs != 2) {
        throw std::runtime_error(
            "[NeuralNet] Unexpected model topology: expected 1 input and 2 outputs, "
            "got " + std::to_string(numInputs) + " inputs and " +
            std::to_string(numOutputs) + " outputs.");
    }

    std::cout << "[NeuralNet] Model loaded successfully from: " << modelPath << "\n";
    std::cout << "[NeuralNet] Provider: " << (usingCUDA_ ? "CUDA" : "CPU") << "\n";
}

// ---------------------------------------------------------------------------
// Softmax: in-place over a raw float buffer of given size
// ---------------------------------------------------------------------------
void NeuralNet::Softmax(float* data, size_t size) {
    float maxVal = data[0];
    for (size_t i = 1; i < size; ++i)
        if (data[i] > maxVal) maxVal = data[i];

    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        data[i] = std::exp(data[i] - maxVal);
        sum += data[i];
    }
    const float invSum = 1.0f / sum;
    for (size_t i = 0; i < size; ++i)
        data[i] *= invSum;
}

// ---------------------------------------------------------------------------
// PredictBatch – batched inference (core implementation)
// ---------------------------------------------------------------------------
std::vector<NeuralNetOutput> NeuralNet::PredictBatch(
        const std::vector<float>& batchInput) {

    if (batchInput.empty() || batchInput.size() % kInputSize != 0) {
        throw std::invalid_argument(
            "[NeuralNet::PredictBatch] Input size (" +
            std::to_string(batchInput.size()) +
            ") must be a positive multiple of " + std::to_string(kInputSize));
    }

    const size_t batchSize = batchInput.size() / kInputSize;

    // -- Create input tensor (wraps caller's memory, no copy) ---------------
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    const std::array<int64_t, 4> inputShape = {
        static_cast<int64_t>(batchSize), kInputPlanes, kBoardSize, kBoardSize};

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        const_cast<float*>(batchInput.data()),
        batchInput.size(),
        inputShape.data(),
        inputShape.size());

    assert(inputTensor.IsTensor());

    // -- Run inference ------------------------------------------------------
    const char* inputNames[]  = {kInputName};
    const char* outputNames[] = {kOutputPolicy, kOutputValue};

    auto outputTensors = session_.Run(
        Ort::RunOptions{nullptr},
        inputNames,
        &inputTensor,
        1,
        outputNames,
        2);

    assert(outputTensors.size() == 2);

    // -- Extract results per sample -----------------------------------------
    const float* policyData = outputTensors[0].GetTensorData<float>();
    const float* valueData  = outputTensors[1].GetTensorData<float>();

    std::vector<NeuralNetOutput> results;
    results.reserve(batchSize);

    for (size_t i = 0; i < batchSize; ++i) {
        std::vector<float> policy(
            policyData + i * kBoardCells,
            policyData + (i + 1) * kBoardCells);
        Softmax(policy.data(), policy.size());

        results.push_back(NeuralNetOutput{std::move(policy), valueData[i]});
    }

    return results;
}

// ---------------------------------------------------------------------------
// Predict (vector overload) – delegates to PredictBatch
// ---------------------------------------------------------------------------
NeuralNetOutput NeuralNet::Predict(const std::vector<float>& inputPlanes) {
    if (inputPlanes.size() != static_cast<size_t>(kInputSize)) {
        throw std::invalid_argument(
            "[NeuralNet::Predict] Expected " + std::to_string(kInputSize) +
            " floats, got " + std::to_string(inputPlanes.size()));
    }
    return PredictBatch(inputPlanes)[0];
}

// ---------------------------------------------------------------------------
// Predict (raw-pointer overload) – wraps into a vector and delegates
// ---------------------------------------------------------------------------
NeuralNetOutput NeuralNet::Predict(const float* inputPlanes, size_t count) {
    if (count != static_cast<size_t>(kInputSize)) {
        throw std::invalid_argument(
            "[NeuralNet::Predict] Expected " + std::to_string(kInputSize) +
            " floats, got " + std::to_string(count));
    }
    std::vector<float> input(inputPlanes, inputPlanes + count);
    return PredictBatch(input)[0];
}

} // namespace hextitan
