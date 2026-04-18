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
# Dependencies from local vendored sources (no network access required)
# =============================================================================
set(HEX_EXTERNAL_DIR ${CMAKE_SOURCE_DIR}/external)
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
