cmake_minimum_required(VERSION 3.20)

# =============================================================================
# 关键修复：强制 CMake 兼容旧版依赖 (Fix for legacy Glad)
# 必须放在 project() 之前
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
add_executable(HexTitan
    src/main.cpp
)

target_include_directories(HexTitan PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

# Link against the new 'glad' target
target_link_libraries(HexTitan PRIVATE
    glfw
    glad
    imgui
)

# Windows-specific: Link OpenGL
if(WIN32)
    target_link_libraries(HexTitan PRIVATE opengl32)
endif()

# Compiler warnings
if(MSVC)
    target_compile_options(HexTitan PRIVATE /W4)
else()
    target_compile_options(HexTitan PRIVATE -Wall -Wextra -Wpedantic)
endif()