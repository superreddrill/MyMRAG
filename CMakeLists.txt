cmake_minimum_required(VERSION 3.16)
project(mrag LANGUAGES C CXX VERSION 1.0.0)

# C++17 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# 启用 FetchContent 自动拉取依赖（首次编译时自动完成，需网络连接）
include(FetchContent)

# 依赖 1：nlohmann/json（header-only）
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
)
FetchContent_MakeAvailable(nlohmann_json)

# 依赖 2：llama.cpp
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    llama
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG        master
)
FetchContent_MakeAvailable(llama)

# 源文件列表
set(MRAG_SOURCES
    src/main.cc
    src/config.cc
    src/chunk.cc
    src/document.cc
    src/llamamodel.cc
    src/vectordatabase.cc
    src/embeddingengine.cc
    src/generationengine.cc
    src/mragapp.cc
)

set(MRAG_HEADERS
    src/config.h
    src/chunk.h
    src/document.h
    src/llamamodel.h
    src/vectordatabase.h
    src/embeddingengine.h
    src/generationengine.h
    src/mragapp.h
)

# 可执行文件
add_executable(mrag ${MRAG_SOURCES} ${MRAG_HEADERS})

# 链接库：llama 和 ggml 是 llama.cpp 编译出的核心目标
target_link_libraries(mrag PRIVATE
    nlohmann_json::nlohmann_json
    llama
    ggml
)

# 头文件包含路径
target_include_directories(mrag PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# 平台特定设置
if(UNIX AND NOT APPLE)
    target_link_libraries(mrag PRIVATE pthread dl)
endif()

# 平台特定设置（Windows）
if(WIN32)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# 告诉 MSVC 源码是 UTF-8 编码（中文注释和字符串常量需要）
# 放在 add_executable 之后才能用 target 级别的编译选项
target_compile_options(mrag PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
