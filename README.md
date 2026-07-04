# MRAG — 基于 llama.cpp 的本地 RAG 问答系统

[![CI](https://github.com/superreddrill/mrag/actions/workflows/ci.yml/badge.svg)](https://github.com/superreddrill/mrag/actions/workflows/ci.yml)

一个完整的本地检索增强生成（RAG）问答系统，使用 llama.cpp 的 C API 作为推理后端，支持离线建库（多文档合并）与在线问答（配置热切换）两种模式，适配 **Windows (MSVC)** 与 **Linux (GCC)** 双平台。


## 1. 环境准备

### 通用依赖

- CMake ≥ 3.16
- C++17 编译器

### Windows

```powershell
# 需要安装 Visual Studio 2022（Community 版免费），勾选 "使用 C++ 的桌面开发"
# 自带 MSVC 编译器和 CMake 支持
```

### Ubuntu 22.04 / 24.04

```bash
sudo apt update
sudo apt install -y build-essential cmake
```

### 项目依赖说明

项目通过 CMake `FetchContent` 自动拉取以下第三方库，**无需手动下载或安装**（首次编译时自动完成，需网络连接）：

| 依赖 | 地址 | 说明 |
|------|------|------|
| llama.cpp | `https://github.com/ggml-org/llama.cpp.git` | 大语言模型推理框架（C API） |
| nlohmann/json | `https://github.com/nlohmann/json.git` | JSON 解析库（header-only，v3.11.3） |

> 若网络环境无法访问 GitHub，可改为手动下载后放入 `llama.cpp-master/` 和 `include/` 目录，并将 CMakeLists.txt 中对应部分从 `FetchContent` 改回 `add_subdirectory` / `target_include_directories` 本地路径方式。

## 2. 模型文件下载

### 嵌入模型（Embedding）
推荐配置：
| 模型 | 下载地址 | 大小 |
|------|---------|------|
| bge-small-zh-v1.5-f16.gguf | [Hugging Face](https://huggingface.co/ChristianAzinn/bge-small-zh-v1.5-gguf) | < 200 MB |

### 生成模型（Generation）
推荐配置：
| 模型 | 下载地址 | 大小 |
|------|---------|------|
| qwen2.5-1.5b-instruct-q4_k_m.gguf | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | ~1 GB |
| qwen2.5-7b-instruct-q4_k_m.gguf（推荐） | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) | ~4.5 GB |

### 放置路径

下载后放入 `models/` 目录：

```
mrag/
├── models/
│   ├── bge-small-zh-v1.5-f16.gguf
│   └── qwen2.5-1.5b-instruct-q4_k_m.gguf
├── config.json
├── CMakeLists.txt
└── src/
```

## 3. 编译
使用以下编译指令之前，请确保你已经cd进入本项目文件夹

### Windows (MSVC)

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

编译完成后，可执行文件位于 `build\bin\Release\mrag.exe`。

> **注意**：源码中包含 UTF-8 中文，CMakeLists.txt 已配置 `/utf-8` 编译选项。

![Windows 编译截图](docs/images/build-windows.png)

### Linux (GCC)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

编译完成后，可执行文件位于 `build/bin/mrag`。

![Linux 编译截图](docs/images/build-linux.png)



```bash
rm -rf build
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build build -j$(nproc)
```

## 4. 运行示例

### 离线建库

将小说 TXT 文件处理为向量数据库，支持**单文档**和**多文档**两种模式。

#### 单文档建库

```bash
# Windows
.\build\bin\Release\mrag.exe --ingest .\data\novel.txt .\data\novel.db

# Linux
./build/bin/mrag --ingest ./data/novel.txt ./data/novel.db
```
![多文档建库截图](docs/images/ingest-single.png)


#### 多文档建库（将多本书合并到一个数据库）

```bash
# Windows
.\build\bin\Release\mrag.exe --ingest .\data\三国.txt .\data\水浒.txt .\data\merged.db

# Linux
./build/bin/mrag --ingest ./data/三国.txt ./data/水浒.txt ./data/merged.db
```

最后一个参数永远是输出数据库路径，之前的参数全部为输入 TXT 文件。Chunk 的元数据会自动带上文档名（如 `[三国演义] 第一回...`）以区分出处。

![多文档建库截图](docs/images/ingest-multi.png)



### 在线问答

加载数据库进行交互式问答，支持**配置热切换**。

```bash
# Windows
.\build\bin\Release\mrag.exe --chat .\data\novel.db

# Linux
./build/bin/mrag --chat ./data/novel.db
```

![在线问答截图](docs/images/chat.png)



## 5. 配置文件说明

编辑项目根目录下的 `config.json` 可调整运行参数。配置热切换 (`/reload`) 可让大部分参数即时生效，无需重启。

| 分组 | 参数 | 说明 | 默认值 | 热切换 |
|------|------|------|--------|--------|
| `models` | `embedding` | 嵌入模型路径 | `./models/bge-small-zh-v1.5-f16.gguf` |  需重建 |
| `models` | `generation` | 生成模型路径 | `./models/qwen2.5-1.5b-instruct-q4_k_m.gguf` |  需重建 |
| `models` | `n_gpu_layers` | GPU 加速层数 | `99` |  需重建 |
| `document` | `chunk_size` | 文档切分字节数 | `800` | 仅建库时 |
| `document` | `overlap_size` | 重叠字节数 | `100` | 仅建库时 |
| `retrieval` | `top_k` | 检索返回片段数 | `5` |  即时 |
| `generation` | `n_ctx` | 生成上下文窗口 | `4096` |  需重建 |
| `generation` | `n_batch` | 生成批处理大小 | `4096` |  需重建 |
| `generation` | `n_ubatch` | 微批处理大小 | `4096` |  需重建 |
| `generation` | `max_output_tokens` | 最大输出 token 数 | `400` |  即时 |
| `generation` | `temperature` | 生成温度 (0~2) | `0.1` |  即时 |
| `generation` | `top_k` | Top-K 采样 | `20` |  即时 |
| `generation` | `top_p` | Top-P (nucleus) 采样 | `0.5` |  即时 |
| `embedding` | `n_ctx` | 嵌入上下文窗口 | `512` |  需重建 |
| `embedding` | `n_batch` | 嵌入批处理大小 | `512` |  需重建 |
| `embedding` | `n_ubatch` | 嵌入微批处理大小 | `512` |  需重建 |

> **热切换说明**：` 即时` 表示 `/reload` 后立即生效；` 需重建` 表示需要重建对应引擎（程序会自动处理并提示）；`仅建库时` 表示只在 `--ingest` 时使用。

> 配置文件不存在时，系统自动使用所有默认值，不会报错。

## 6. 已知问题与局限性

1. **仅支持 TXT 格式**：文档输入仅支持 UTF-8 编码的纯文本文件。
2. **上下文窗口限制**：生成模型的上下文窗口由 `gen_n_ctx` 决定（默认 4096），超出时会跳过推理并提示警告。
3. **内存占用**：同时加载嵌入模型和生成模型需要额外内存，建议至少 8GB RAM。
4. **小模型幻觉**：本项目测试时使用的1.5B 参数的生成模型推理能力有限，在跨片段推理时可能产生不准确的回答。建议使用 7B 或更大模型以获得更好效果。
5. **API 兼容性**：llama.cpp 的 C API 仍在快速演进中，若编译时遇到 API 变更，请参考最新的 `llama.h` 头文件调整。

## 7. 项目结构


```
mrag/
├── CMakeLists.txt              # CMake 构建配置（双平台）
├── README.md                   # 本文件
├── DESIGN.md                   # 设计说明文档
├── config.json                 # 运行时配置文件
└── src/
    ├── main.cc                 # 程序入口，命令行解析
    ├── config.h / .cc          # 配置管理模块
    ├── chunk.h / .cc           # 数据结构模块
    ├── document.h / .cc        # 文档处理模块
    ├── vectordatabase.h / .cc  # 向量数据库模块
    ├── llamamodel.h / .cc      # 模型基类（RAII）
    ├── embeddingengine.h / .cc # 向量嵌入引擎
    ├── generationengine.h / .cc # 生成推理引擎
    └── mragapp.h / .cc         # 应用主体（多文档/热切换）
```

### 测试者需自行准备的目录和文件

以下内容**不在提交范围内**，请按 §1 和 §2 的说明自行获取：

```
mrag/                   
├── （提交的文件，见上表）
├── models/                     # ← 自行创建，放 GGUF 模型文件
│   ├── bge-small-zh-v1.5-f16.gguf
│   └── qwen2.5-1.5b-instruct-q4_k_m.gguf
└── data/                       # ← 自行创建，放待处理的 TXT 文件
    └── novel.txt
```
