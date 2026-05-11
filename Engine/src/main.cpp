#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"

#include "core/HexBoard.hpp"
#include "core/MCTS.hpp"
#include "core/TimeControl.hpp"
#include "inference/NeuralNet.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <cmath>
#include <future>
#include <chrono>
#include <optional>
#include <memory>
#include <vector>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <string>
#include <filesystem>

static void glfwErrorCallback(int error, const char* description) {
    std::cerr << "GLFW Error " << error << ": " << description << std::endl;
}

// Pointy-topped hexagon math constants
static constexpr float HEX_SIZE = 25.0f;
static constexpr float SQRT3 = 1.7320508075688772f;  // sqrt(3)

// Game state enum
enum class GameState {
    Playing,
    RedWins,
    BlueWins
};

// Calculate hex vertices for a pointy-topped hexagon
static void getHexVertices(float cx, float cy, float size, ImVec2* outVerts) {
    for (int i = 0; i < 6; ++i) {
        float angle = (3.14159265358979323846f / 180.0f) * (60.0f * i - 30.0f);
        outVerts[i] = ImVec2(cx + size * std::cos(angle), cy + size * std::sin(angle));
    }
}

// Check if a point is inside a hexagon (approximation using distance)
static bool isPointInHex(float px, float py, float cx, float cy, float size) {
    float dx = std::abs(px - cx);
    float dy = std::abs(py - cy);
    
    // Quick bounding box check
    if (dx > size || dy > size * SQRT3 / 2.0f) return false;
    
    // More precise hexagon check
    return (size * SQRT3 / 2.0f - dy) * size > dx * size * 0.5f ||
           dx < size * 0.5f;
}

// Convert board index (0..120) to Hex notation (e.g., "A1", "K11")
static std::string getMoveString(int cell) {
    int row = cell / HexTitan::BOARD_SIZE;  // 0-10
    int col = cell % HexTitan::BOARD_SIZE;  // 0-10
    
    char colChar = 'a' + static_cast<char>(col);  // 'a'..'k'
    int rowNum = row + 1;  // 1..11
    
    std::ostringstream oss;
    oss << colChar << rowNum;
    return oss.str();
}

// Save game to SGF file
static std::string saveSGF(const std::vector<int>& history, bool redWon, bool blueWon) {
    // Generate filename with timestamp
    std::time_t now = std::time(nullptr);
    std::tm* ltm = std::localtime(&now);
    
    std::ostringstream filenameStream;
    filenameStream << "hextitan_game_"
                   << std::put_time(ltm, "%Y%m%d_%H%M%S")
                   << ".sgf";
    std::string filename = filenameStream.str();
    
    // Build SGF content
    std::ostringstream sgf;
    sgf << "(;GM[11]SZ[11]\n";
    sgf << "AP[HexTitan:2.9.0]\n";
    sgf << "PB[Red]PW[Blue]\n";
    
    // Result
    if (redWon) {
        sgf << "RE[B+R]\n";  // Black (Red/First player) wins by resignation
    } else if (blueWon) {
        sgf << "RE[W+R]\n";  // White (Blue/Second player) wins by resignation
    } else {
        sgf << "RE[?]\n";    // Unknown/unfinished
    }
    
    // Moves: Even indices = Red (B), Odd indices = Blue (W)
    for (size_t i = 0; i < history.size(); ++i) {
        const char* player = (i % 2 == 0) ? "B" : "W";
        sgf << ";" << player << "[" << getMoveString(history[i]) << "]";
        
        // Line break every 10 moves for readability
        if ((i + 1) % 10 == 0) {
            sgf << "\n";
        }
    }
    
    sgf << "\n)";
    
    // Write to file
    std::ofstream outFile(filename);
    if (outFile.is_open()) {
        outFile << sgf.str();
        outFile.close();
        return filename;
    }
    
    return "";  // Failed to save
}

struct AITurnClockRecord {
    int budgetMs{0};
    int spentMs{0};
};

static std::string formatClockMs(int totalMs) {
    const int clampedMs = std::max(0, totalMs);
    const int totalSeconds = clampedMs / 1000;
    const int minutes = totalSeconds / 60;
    const int seconds = totalSeconds % 60;

    std::ostringstream oss;
    oss << minutes << ":" << std::setw(2) << std::setfill('0') << seconds;
    return oss.str();
}

static void addModelCandidate(
        std::vector<std::filesystem::path>& candidates,
        const std::filesystem::path& path) {
    if (!path.empty()) {
        candidates.push_back(path);
    }
}

static std::optional<std::string> readEnvironmentVariable(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    size_t valueLength = 0;
    if (_dupenv_s(&value, &valueLength, name) != 0 || value == nullptr) {
        return std::nullopt;
    }

    std::string result(value);
    std::free(value);
    return result;
#else
    if (const char* value = std::getenv(name)) {
        return std::string(value);
    }
    return std::nullopt;
#endif
}

static std::vector<std::filesystem::path> buildModelCandidates(int argc, char** argv) {
    std::vector<std::filesystem::path> candidates;
    constexpr const char* modelName = "hextitan_v2_rl.onnx";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i] != nullptr ? argv[i] : "";
        if (arg == "--model" && i + 1 < argc) {
            addModelCandidate(candidates, argv[++i]);
        } else if (arg.rfind("--model=", 0) == 0) {
            addModelCandidate(candidates, arg.substr(std::string("--model=").size()));
        }
    }

    if (const auto envModelPath = readEnvironmentVariable("HEXTITAN_MODEL_PATH")) {
        addModelCandidate(candidates, *envModelPath);
    }

    const auto cwd = std::filesystem::current_path();
    std::filesystem::path exeDir;
    if (argc > 0 && argv[0] != nullptr && argv[0][0] != '\0') {
        exeDir = std::filesystem::absolute(argv[0]).parent_path();
    }

    addModelCandidate(candidates, exeDir / modelName);
    addModelCandidate(candidates, exeDir / "Models" / modelName);
    addModelCandidate(candidates, cwd / modelName);
    addModelCandidate(candidates, cwd / "Models" / modelName);
    addModelCandidate(candidates, cwd / "Training" / "models" / modelName);
    addModelCandidate(candidates, cwd / ".." / "Models" / modelName);
    addModelCandidate(candidates, cwd / ".." / ".." / "Models" / modelName);
    addModelCandidate(candidates, cwd / ".." / "Training" / "models" / modelName);
    addModelCandidate(candidates, cwd / ".." / ".." / "Training" / "models" / modelName);

    return candidates;
}

static std::optional<std::filesystem::path> resolveModelPath(
        const std::vector<std::filesystem::path>& candidatePaths) {
    for (const auto& path : candidatePaths) {
        if (std::filesystem::exists(path)) {
            return std::filesystem::absolute(path);
        }
    }
    return std::nullopt;
}

int main(int argc, char** argv) {
    // Initialize GLFW
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }

    // Configure OpenGL context
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // Create window (1280x720)
    GLFWwindow* window = glfwCreateWindow(1280, 720, "HexTitan v2.9.0", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // Enable vsync

    // Initialize Glad
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize Glad!" << std::endl;
        glfwDestroyWindow(window);
        glfwTerminate();
        return -1;
    }
    std::cout << "Titan Engine v2.9.0 Online" << std::endl;
    std::cout << "OpenGL " << glGetString(GL_VERSION) << " loaded" << std::endl;

    // Initialize ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    (void)io;

    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    // Game state
    HexTitan::HexBoard board;
    GameState gameState = GameState::Playing;
    bool humanPlaysRed = true;  // Human plays Red (first) by default
    bool aiThinking = false;
    std::future<HexTitan::MCTS::TimedSearchResult> aiFuture;
    std::vector<int> moveHistory;  // History of all moves for undo feature
    const HexTitan::TimeControlConfig aiTimeConfig{};
    HexTitan::GameClockState aiClock =
        HexTitan::TimeControl::makeInitialState(aiTimeConfig);
    std::optional<HexTitan::TurnBudgetDecision> pendingBudgetDecision;
    std::shared_ptr<std::atomic<bool>> aiCancelRequested;
    std::vector<AITurnClockRecord> aiTurnClockHistory;
    std::string sgfStatusMessage;   // Status message for SGF export
    float sgfStatusTimer = 0.0f;    // Timer to show status message

    // Lambda to check if it's human's turn
    auto isHumanTurn = [&]() {
        if (humanPlaysRed) {
            return board.sideToMove == HexTitan::Player::Red;
        } else {
            return board.sideToMove == HexTitan::Player::Blue;
        }
    };

    auto syncClockDisplayFromHistory = [&]() {
        if (!aiTurnClockHistory.empty()) {
            aiClock.lastBudgetMs = aiTurnClockHistory.back().budgetMs;
            aiClock.lastSpentMs = aiTurnClockHistory.back().spentMs;
        } else {
            aiClock.lastBudgetMs = 0;
            aiClock.lastSpentMs = 0;
        }
    };

    auto cancelActiveAiSearch = [&]() {
        if (aiCancelRequested) {
            aiCancelRequested->store(true, std::memory_order_release);
        }

        if (aiFuture.valid()) {
            try {
                aiFuture.wait();
                aiFuture.get();
            } catch (const std::exception& ex) {
                std::cerr << "[MCTS] Cancelled AI task ended with exception: "
                          << ex.what() << std::endl;
            } catch (...) {
                std::cerr << "[MCTS] Cancelled AI task ended with unknown exception."
                          << std::endl;
            }
        }

        aiCancelRequested.reset();
        aiThinking = false;
    };

    // Lambda to reset the game
    auto resetGame = [&]() {
        cancelActiveAiSearch();
        board = HexTitan::HexBoard();
        gameState = GameState::Playing;
        moveHistory.clear();
        pendingBudgetDecision.reset();
        aiTurnClockHistory.clear();
        HexTitan::TimeControl::reset(aiClock, aiTimeConfig);
    };

    // Lambda to undo last move pair (human + AI response)
    auto undoMoves = [&]() {
        if (moveHistory.size() < 2 || aiThinking) return;

        // Remove the last 2 moves (human's move and AI's response)
        moveHistory.pop_back();
        moveHistory.pop_back();

        if (!aiTurnClockHistory.empty()) {
            HexTitan::TimeControl::refundSpentTime(
                aiClock, aiTimeConfig, aiTurnClockHistory.back().spentMs);
            aiTurnClockHistory.pop_back();
        }
        syncClockDisplayFromHistory();

        // Reset board and replay all remaining moves
        board = HexTitan::HexBoard();
        for (int move : moveHistory) {
            board.doMove(move);
        }

        // Reset game state in case we undid from a win/loss
        gameState = GameState::Playing;
    };

    // =========================================================================
    // Load Neural Network – persistent instance used by MCTS
    // =========================================================================
    std::unique_ptr<hextitan::NeuralNet> brain;
    {
        const auto candidatePaths = buildModelCandidates(argc, argv);
        const auto resolvedPath = resolveModelPath(candidatePaths);

        if (!resolvedPath.has_value()) {
            std::cerr << "[Main] CRITICAL WARNING: Could not find ONNX model in any of the following paths:" << std::endl;
            for (const auto& path : candidatePaths) {
                std::cerr << "  - " << path.string() << std::endl;
            }
            std::cerr << "[Main] AI WILL NOT WORK. Place hextitan_v2_rl.onnx next to the executable, "
                         "under Models, or pass --model <path>." << std::endl;
        } else {
            try {
                std::cout << "[Main] Found model at: " << resolvedPath->string() << std::endl;
                brain = std::make_unique<hextitan::NeuralNet>(resolvedPath->string());

                // Sanity check: run a dummy inference
                std::vector<float> dummyInput(3 * 11 * 11, 0.0f);
                auto result = brain->Predict(dummyInput);

                auto maxIt = std::max_element(result.policy.begin(), result.policy.end());
                int  bestIdx  = static_cast<int>(std::distance(result.policy.begin(), maxIt));
                float bestProb = *maxIt;

                std::cout << std::fixed << std::setprecision(4);
                std::cout << "[AI Sanity Check] Value : " << result.value << std::endl;
                std::cout << "[AI Sanity Check] Best move index: " << bestIdx
                          << "  prob: " << bestProb << std::endl;
                std::cout << "[AI Sanity Check] PASSED" << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "[Main] AI Init Failed: " << e.what() << std::endl;
                std::cerr << "[Main] Continuing without neural network." << std::endl;
            }
        }
    }

    // Main loop
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        // Start ImGui frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Colors
        ImU32 colRed = IM_COL32(220, 60, 60, 255);
        ImU32 colBlue = IM_COL32(60, 100, 220, 255);
        ImU32 colGrey = IM_COL32(80, 80, 80, 255);
        ImU32 colOutline = IM_COL32(255, 255, 255, 255);
        ImU32 colText = IM_COL32(255, 255, 255, 200);
        ImU32 colHighlight = IM_COL32(255, 255, 100, 100);

        // ===== CONTROL PANEL WINDOW =====
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(200, 180), ImGuiCond_FirstUseEver);
        ImGui::Begin("Control Panel", nullptr, ImGuiWindowFlags_NoCollapse);

        // Status text
        const char* statusText = "Your Turn";
        ImVec4 statusColor = ImVec4(0.4f, 1.0f, 0.4f, 1.0f);

        if (gameState == GameState::RedWins) {
            statusText = "Red Wins!";
            statusColor = ImVec4(1.0f, 0.3f, 0.3f, 1.0f);
        } else if (gameState == GameState::BlueWins) {
            statusText = "Blue Wins!";
            statusColor = ImVec4(0.3f, 0.5f, 1.0f, 1.0f);
        } else if (aiThinking) {
            statusText = "AI Thinking...";
            statusColor = ImVec4(1.0f, 1.0f, 0.3f, 1.0f);
        } else if (!isHumanTurn()) {
            statusText = "AI's Turn";
            statusColor = ImVec4(1.0f, 0.8f, 0.3f, 1.0f);
        }

        ImGui::TextColored(statusColor, "%s", statusText);
        ImGui::Separator();

        // Move count
        ImGui::Text("Moves: %d", board.moveCount);

        // Current player indicator
        const char* currentPlayerText = (board.sideToMove == HexTitan::Player::Red) ? "Current: Red" : "Current: Blue";
        ImVec4 currentColor = (board.sideToMove == HexTitan::Player::Red) 
            ? ImVec4(1.0f, 0.3f, 0.3f, 1.0f) 
            : ImVec4(0.3f, 0.5f, 1.0f, 1.0f);
        ImGui::TextColored(currentColor, "%s", currentPlayerText);
        ImGui::Text("AI Time Left: %s", formatClockMs(aiClock.remainingTimeMs).c_str());
        if (aiThinking && pendingBudgetDecision) {
            ImGui::Text("Current Budget: %.2fs",
                        static_cast<float>(pendingBudgetDecision->budgetMs) / 1000.0f);
        } else {
            ImGui::Text("Last Budget: %.2fs",
                        static_cast<float>(aiClock.lastBudgetMs) / 1000.0f);

            if (gameState == GameState::Playing) {
                const int projectedNextBudgetMs =
                    HexTitan::TimeControl::projectNextAiBudgetMs(
                        aiTimeConfig,
                        board.moveCount,
                        aiClock.remainingTimeMs,
                        isHumanTurn());
                ImGui::Text("Projected Next: %.2fs",
                            static_cast<float>(projectedNextBudgetMs) / 1000.0f);
            }
        }
        ImGui::Text("Last Spent: %.2fs",
                    static_cast<float>(aiClock.lastSpentMs) / 1000.0f);

        ImGui::Separator();

        // New Game button
        if (ImGui::Button("New Game", ImVec2(-1, 0))) {
            resetGame();
        }

        // Undo button - disabled if AI is thinking or not enough moves
        bool canUndo = !aiThinking && moveHistory.size() >= 2 && isHumanTurn() && gameState == GameState::Playing;
        if (!canUndo) {
            ImGui::BeginDisabled();
        }
        if (ImGui::Button("Undo", ImVec2(-1, 0))) {
            undoMoves();
        }
        if (!canUndo) {
            ImGui::EndDisabled();
        }

        // Export SGF button - disabled if no moves
        bool canExport = !moveHistory.empty();
        if (!canExport) {
            ImGui::BeginDisabled();
        }
        if (ImGui::Button("Export SGF", ImVec2(-1, 0))) {
            bool redWon = (gameState == GameState::RedWins);
            bool blueWon = (gameState == GameState::BlueWins);
            std::string savedFile = saveSGF(moveHistory, redWon, blueWon);
            if (!savedFile.empty()) {
                sgfStatusMessage = "Saved: " + savedFile;
            } else {
                sgfStatusMessage = "Failed to save SGF!";
            }
            sgfStatusTimer = 3.0f;  // Show message for 3 seconds
        }
        if (!canExport) {
            ImGui::EndDisabled();
        }

        // Show SGF status message
        if (sgfStatusTimer > 0.0f) {
            sgfStatusTimer -= io.DeltaTime;
            ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.3f, 1.0f), "%s", sgfStatusMessage.c_str());
        }

        ImGui::Separator();

        // Play as Red/Blue radio buttons (disabled during game)
        ImGui::Text("Play as:");
        bool canChangeSide = (board.moveCount == 0 && !aiThinking);
        if (!canChangeSide) {
            ImGui::BeginDisabled();
        }
        if (ImGui::RadioButton("Red (First)", humanPlaysRed)) {
            humanPlaysRed = true;
            resetGame();
        }
        if (ImGui::RadioButton("Blue (Second)", !humanPlaysRed)) {
            humanPlaysRed = false;
            resetGame();
        }
        if (!canChangeSide) {
            ImGui::EndDisabled();
        }

        ImGui::End();

        // ===== BOARD WINDOW =====
        ImGui::SetNextWindowPos(ImVec2(220, 0));
        ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x - 220, io.DisplaySize.y));
        ImGui::Begin("HexTitan Board", nullptr,
            ImGuiWindowFlags_NoTitleBar |
            ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoScrollbar |
            ImGuiWindowFlags_NoCollapse);

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        ImVec2 windowPos = ImGui::GetWindowPos();
        ImVec2 windowSize = ImGui::GetWindowSize();

        // Calculate offset to center the hex grid within board window
        float hexWidth = SQRT3 * HEX_SIZE;
        float hexHeight = 2.0f * HEX_SIZE;
        float vertSpacing = hexHeight * 0.75f;

        float gridWidth = hexWidth * HexTitan::BOARD_SIZE + hexWidth * 0.5f * (HexTitan::BOARD_SIZE - 1);
        float gridHeight = vertSpacing * (HexTitan::BOARD_SIZE - 1) + hexHeight;

        float offsetX = windowPos.x + (windowSize.x - gridWidth) * 0.5f + hexWidth * 0.5f;
        float offsetY = windowPos.y + (windowSize.y - gridHeight) * 0.5f + HEX_SIZE;

        // Mouse state for click detection
        ImVec2 mousePos = ImGui::GetMousePos();
        bool mouseClicked = ImGui::IsMouseClicked(ImGuiMouseButton_Left);
        int clickedCell = -1;
        int hoveredCell = -1;

        // Draw all hexagons
        for (int i = 0; i < HexTitan::NUM_CELLS; ++i) {
            int row = i / HexTitan::BOARD_SIZE;
            int col = i % HexTitan::BOARD_SIZE;

            // Calculate hex center (pointy-topped with row offset)
            float cx = offsetX + col * hexWidth + row * hexWidth * 0.5f;
            float cy = offsetY + row * vertSpacing;

            // Check for hover/click
            bool isHovered = isPointInHex(mousePos.x, mousePos.y, cx, cy, HEX_SIZE);
            if (isHovered) {
                hoveredCell = i;
                if (mouseClicked) {
                    clickedCell = i;
                }
            }

            // Determine fill color based on owner
            ImU32 fillColor = colGrey;
            HexTitan::Player owner = board.getPlayerAt(i);
            if (owner == HexTitan::Player::Red) {
                fillColor = colRed;
            } else if (owner == HexTitan::Player::Blue) {
                fillColor = colBlue;
            }

            // Get hex vertices
            ImVec2 verts[6];
            getHexVertices(cx, cy, HEX_SIZE, verts);

            // Draw filled hexagon
            drawList->AddConvexPolyFilled(verts, 6, fillColor);

            // Highlight hovered empty cell (if human's turn and not AI thinking)
            if (isHovered && owner == HexTitan::Player::None && 
                isHumanTurn() && !aiThinking && gameState == GameState::Playing) {
                drawList->AddConvexPolyFilled(verts, 6, colHighlight);
            }

            // Draw outline
            drawList->AddPolyline(verts, 6, colOutline, ImDrawFlags_Closed, 2.0f);

            // Draw cell index for debugging (optional - can be removed)
            char label[8];
            snprintf(label, sizeof(label), "%d", i);
            ImVec2 textSize = ImGui::CalcTextSize(label);
            drawList->AddText(ImVec2(cx - textSize.x * 0.5f, cy - textSize.y * 0.5f), colText, label);
        }

        // Handle human click - make a move if it's human's turn
        if (clickedCell >= 0 && board.isCellEmpty(clickedCell) && 
            isHumanTurn() && !aiThinking && gameState == GameState::Playing) {
            
            HexTitan::Player movingPlayer = board.sideToMove;
            board.doMove(clickedCell);
            moveHistory.push_back(clickedCell);  // Record move in history

            // Check for win
            if (board.checkWin(movingPlayer)) {
                gameState = (movingPlayer == HexTitan::Player::Red) ? GameState::RedWins : GameState::BlueWins;
            }
        }

        // AI turn logic
        if (gameState == GameState::Playing && !isHumanTurn() && !aiThinking && brain) {
            pendingBudgetDecision = HexTitan::TimeControl::decideTurnBudget(
                aiTimeConfig,
                HexTitan::TurnBudgetRequest{board.moveCount, aiClock.remainingTimeMs});

            HexTitan::MCTS::SearchOptions searchOptions;
            searchOptions.timeLimitMs = pendingBudgetDecision->budgetMs;
            aiCancelRequested = std::make_shared<std::atomic<bool>>(false);
            searchOptions.cancelRequested = aiCancelRequested.get();

            // Start AI thinking in background thread
            aiThinking = true;
            aiFuture = std::async(
                std::launch::async,
                [boardCopy = board, netPtr = brain.get(), searchOptions]() {
                    return HexTitan::MCTS::runTimedSearch(boardCopy, netPtr, searchOptions);
            });
        }

        // Check if AI has finished thinking
        if (aiThinking && aiFuture.valid()) {
            auto status = aiFuture.wait_for(std::chrono::milliseconds(0));
            if (status == std::future_status::ready) {
                const auto searchResult = aiFuture.get();
                aiThinking = false;
                aiCancelRequested.reset();
                int aiMove = searchResult.bestMove;
                bool usedEmergencyFallback = false;

                if (gameState == GameState::Playing &&
                    (aiMove < 0 || !board.isCellEmpty(aiMove))) {
                    aiMove = HexTitan::MCTS::selectFallbackMove(board);
                    usedEmergencyFallback = aiMove >= 0;
                }

                if (pendingBudgetDecision) {
                    HexTitan::TimeControl::applySpentTime(
                        aiClock,
                        searchResult.elapsedMs,
                        pendingBudgetDecision->budgetMs);

                    const double simsPerSec = searchResult.elapsedMs > 0
                        ? static_cast<double>(searchResult.simulations) * 1000.0
                            / static_cast<double>(searchResult.elapsedMs)
                        : 0.0;

                    std::cout << std::fixed << std::setprecision(2)
                              << "[TimeControl] Phase="
                              << HexTitan::TimeControl::phaseName(
                                     pendingBudgetDecision->phase)
                              << " | Remaining=" << aiClock.remainingTimeMs
                              << "ms | Budget=" << pendingBudgetDecision->budgetMs
                              << "ms | Spent=" << searchResult.elapsedMs
                              << "ms | Sims=" << searchResult.simulations
                              << " | Sims/s=" << simsPerSec
                              << " | EarlyStop="
                              << (searchResult.earlyTerminated ? "Yes" : "No")
                              << " | Fallback="
                              << (usedEmergencyFallback ? "gui"
                                  : (searchResult.usedFallbackMove ? "search" : "none"))
                              << std::endl;
                }

                if (aiMove >= 0 && board.isCellEmpty(aiMove)
                    && gameState == GameState::Playing) {
                    HexTitan::Player movingPlayer = board.sideToMove;
                    board.doMove(aiMove);
                    moveHistory.push_back(aiMove);  // Record AI move in history
                    aiTurnClockHistory.push_back(AITurnClockRecord{
                        pendingBudgetDecision ? pendingBudgetDecision->budgetMs : 0,
                        searchResult.elapsedMs,
                    });
                    syncClockDisplayFromHistory();

                    // Check for win
                    if (board.checkWin(movingPlayer)) {
                        gameState = (movingPlayer == HexTitan::Player::Red) ? GameState::RedWins : GameState::BlueWins;
                    }
                } else if (gameState == GameState::Playing) {
                    std::cerr << "[MCTS] ERROR: AI failed to produce a legal move." << std::endl;
                }

                pendingBudgetDecision.reset();
            }
        }

        ImGui::End();

        // Render
        ImGui::Render();
        int display_w, display_h;
        glfwGetFramebufferSize(window, &display_w, &display_h);
        glViewport(0, 0, display_w, display_h);
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    cancelActiveAiSearch();

    // Cleanup
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
