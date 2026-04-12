cmake_minimum_required(VERSION 3.20)

# =============================================================================
# Phase 6: Deep Learning Integration - ONNX Runtime GPU v1.23.2
# =============================================================================
set(CMAKE_POLICY_VERSION_MINIMUM "3.5")

project(HexTitan
    VERSION 2.9.0
    LANGUAGES C CXX
)

# C++20 Required
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Output Directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# =============================================================================
# ONNX Runtime Configuration
# =============================================================================
set(ONNX_ROOT ${CMAKE_SOURCE_DIR}/libs/onnxruntime)

if(NOT EXISTS ${ONNX_ROOT})
    message(FATAL_ERROR "ONNX Runtime not found at: ${ONNX_ROOT}")
endif()

# Include and library directories
include_directories(${ONNX_ROOT}/include)
link_directories(${ONNX_ROOT}/lib)

# =============================================================================
# Dependencies via FetchContent (OFFICIAL GITHUB REPOS)
# =============================================================================
include(FetchContent)

# -----------------------------------------------------------------------------
# 1. GLFW (Official)
# -----------------------------------------------------------------------------
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.3.8
)
FetchContent_MakeAvailable(glfw)

# -----------------------------------------------------------------------------
# 2. Glad (Official libigl mirror)
# Using this to bypass the "Python generator" error on Windows
# -----------------------------------------------------------------------------
FetchContent_Declare(
    glad
    GIT_REPOSITORY https://github.com/libigl/libigl-glad.git
    GIT_TAG        09b4969
)
FetchContent_MakeAvailable(glad)

# -----------------------------------------------------------------------------
# 3. ImGui (Official)
# -----------------------------------------------------------------------------
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        docking
)
FetchContent_MakeAvailable(imgui)

# Create ImGui library manually
add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    # Backends
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

# ImGui needs glad headers
target_link_libraries(imgui PUBLIC glad glfw)

# =============================================================================
# Main Executable
# =============================================================================
# 自动查找 src 目录下的所有 .cpp 和 .h 文件
file(GLOB_RECURSE SOURCES "src/*.cpp" "src/*.h" "src/*.hpp")
list(FILTER SOURCES EXCLUDE REGEX "main_selfplay\\.cpp$")
list(FILTER SOURCES EXCLUDE REGEX "main_arena\\.cpp$")

add_executable(HexTitan
    ${SOURCES}
)

target_include_directories(HexTitan PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${ONNX_ROOT}/include
)

# Link libraries: OpenGL, GLFW, ImGui, ONNX Runtime
target_link_libraries(HexTitan PRIVATE
    glfw
    glad
    imgui
    onnxruntime
    onnxruntime_providers_cuda
)

# Windows-specific: Link OpenGL
if(WIN32)
    target_link_libraries(HexTitan PRIVATE opengl32)
endif()

# Compiler warnings
if(MSVC)
    target_compile_options(HexTitan PRIVATE /W4 /utf-8)
else()
    target_compile_options(HexTitan PRIVATE -Wall -Wextra -Wpedantic)
endif()

# =============================================================================
# Post-Build: Copy ONNX Runtime DLLs (GPU version has multiple DLLs)
# =============================================================================
set(ORT_DLLS
    "${ONNX_ROOT}/lib/onnxruntime.dll"
    "${ONNX_ROOT}/lib/onnxruntime_providers_cuda.dll"
    "${ONNX_ROOT}/lib/onnxruntime_providers_shared.dll"
)

add_custom_command(TARGET HexTitan POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ORT_DLLS}
        $<TARGET_FILE_DIR:HexTitan>
    COMMENT "Copying ONNX Runtime DLLs to output directory..."
)

# =============================================================================
# Self-Play Executable (headless, no GUI dependencies)
# =============================================================================
add_executable(HexTitan_SelfPlay
    src/main_selfplay.cpp
    src/inference/NeuralNet.cpp
)

target_include_directories(HexTitan_SelfPlay PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${ONNX_ROOT}/include
)

target_link_libraries(HexTitan_SelfPlay PRIVATE
    onnxruntime
    onnxruntime_providers_cuda
)

if(MSVC)
    target_compile_options(HexTitan_SelfPlay PRIVATE /W4 /utf-8)
else()
    target_compile_options(HexTitan_SelfPlay PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_custom_command(TARGET HexTitan_SelfPlay POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ORT_DLLS}
        $<TARGET_FILE_DIR:HexTitan_SelfPlay>
    COMMENT "Copying ONNX Runtime DLLs for SelfPlay..."
)

# =============================================================================
# Arena Executable (headless, dual-model evaluation)
# =============================================================================
add_executable(HexTitan_Arena
    src/main_arena.cpp
    src/inference/NeuralNet.cpp
)

target_include_directories(HexTitan_Arena PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${ONNX_ROOT}/include
)

target_link_libraries(HexTitan_Arena PRIVATE
    onnxruntime
    onnxruntime_providers_cuda
)

if(MSVC)
    target_compile_options(HexTitan_Arena PRIVATE /W4 /utf-8)
else()
    target_compile_options(HexTitan_Arena PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_custom_command(TARGET HexTitan_Arena POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ORT_DLLS}
        $<TARGET_FILE_DIR:HexTitan_Arena>
    COMMENT "Copying ONNX Runtime DLLs for Arena..."
)
