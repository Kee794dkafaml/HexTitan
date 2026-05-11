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

option(HEXTITAN_BUILD_EXTRA_TOOLS "Build self-play, arena, and engine test targets" OFF)

# Output Directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# =============================================================================
# ONNX Runtime Configuration
# =============================================================================
set(ONNX_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime)

if(NOT EXISTS ${ONNX_ROOT})
    message(FATAL_ERROR "ONNX Runtime not found at: ${ONNX_ROOT}")
endif()

# Include and library directories
include_directories(${ONNX_ROOT}/include)
link_directories(${ONNX_ROOT}/lib)

# =============================================================================
# Dependencies from local vendored sources (no network access required)
# =============================================================================
set(HEX_EXTERNAL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../external)
set(GLFW_SOURCE_DIR ${HEX_EXTERNAL_DIR}/glfw)
set(GLAD_SOURCE_DIR ${HEX_EXTERNAL_DIR}/glad)
set(IMGUI_SOURCE_DIR ${HEX_EXTERNAL_DIR}/imgui)

foreach(dep_dir IN ITEMS ${GLFW_SOURCE_DIR} ${GLAD_SOURCE_DIR} ${IMGUI_SOURCE_DIR})
    if(NOT EXISTS ${dep_dir})
        message(FATAL_ERROR
            "Required local dependency not found: ${dep_dir}\n"
            "Expected vendored sources under ${HEX_EXTERNAL_DIR}.")
    endif()
endforeach()

# -----------------------------------------------------------------------------
# 1. GLFW
# -----------------------------------------------------------------------------
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(${GLFW_SOURCE_DIR} ${CMAKE_BINARY_DIR}/external/glfw)

# -----------------------------------------------------------------------------
# 2. Glad
# -----------------------------------------------------------------------------
add_subdirectory(${GLAD_SOURCE_DIR} ${CMAKE_BINARY_DIR}/external/glad)

# Create ImGui library manually
add_library(imgui STATIC
    ${IMGUI_SOURCE_DIR}/imgui.cpp
    ${IMGUI_SOURCE_DIR}/imgui_demo.cpp
    ${IMGUI_SOURCE_DIR}/imgui_draw.cpp
    ${IMGUI_SOURCE_DIR}/imgui_tables.cpp
    ${IMGUI_SOURCE_DIR}/imgui_widgets.cpp
    # Backends
    ${IMGUI_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(imgui PUBLIC
    ${IMGUI_SOURCE_DIR}
    ${IMGUI_SOURCE_DIR}/backends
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
    ${CMAKE_CURRENT_SOURCE_DIR}/src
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

set(HEXTITAN_COMPETITION_MODEL
    "${CMAKE_CURRENT_SOURCE_DIR}/../Models/hextitan_v2_rl.onnx")

if(EXISTS "${HEXTITAN_COMPETITION_MODEL}")
    add_custom_command(TARGET HexTitan POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${HEXTITAN_COMPETITION_MODEL}"
            $<TARGET_FILE_DIR:HexTitan>
        COMMENT "Copying HexTitan competition model to output directory..."
    )
else()
    message(WARNING
        "Competition model not found at ${HEXTITAN_COMPETITION_MODEL}. "
        "HexTitan can still run if you pass --model <path> or set HEXTITAN_MODEL_PATH.")
endif()

if(HEXTITAN_BUILD_EXTRA_TOOLS)
    # =========================================================================
    # Self-Play Executable (headless, no GUI dependencies)
    # =========================================================================
    add_executable(HexTitan_SelfPlay
        src/main_selfplay.cpp
        src/inference/NeuralNet.cpp
    )

    target_include_directories(HexTitan_SelfPlay PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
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

    # =========================================================================
    # Arena Executable (headless, dual-model evaluation)
    # =========================================================================
    add_executable(HexTitan_Arena
        src/main_arena.cpp
        src/inference/NeuralNet.cpp
    )

    target_include_directories(HexTitan_Arena PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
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

    # =========================================================================
    # Lightweight Engine Tests (no external test framework)
    # =========================================================================
    add_executable(HexTitan_EngineTests
        tests/test_time_control.cpp
        src/inference/NeuralNet.cpp
    )

    target_include_directories(HexTitan_EngineTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${ONNX_ROOT}/include
    )

    target_link_libraries(HexTitan_EngineTests PRIVATE
        onnxruntime
        onnxruntime_providers_cuda
    )

    if(MSVC)
        target_compile_options(HexTitan_EngineTests PRIVATE /W4 /utf-8)
    else()
        target_compile_options(HexTitan_EngineTests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_custom_command(TARGET HexTitan_EngineTests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ORT_DLLS}
            $<TARGET_FILE_DIR:HexTitan_EngineTests>
        COMMENT "Copying ONNX Runtime DLLs for EngineTests..."
    )
endif()
