# MRAG 设计说明文档

## 架构概览

MRAG 是一个基于 llama.cpp 的本地 RAG（检索增强生成）问答系统。系统从零构建，覆盖文档处理、向量嵌入、向量检索和大模型生成四大核心模块，严格遵循 C++17 标准与 RAII 资源管理原则。

### 模块总览

| 模块              | 文件                   | 职责                         | 依赖                  |
| ----------------- | ---------------------- | ---------------------------- | --------------------- |
| main              | main.cc                | 命令行解析、双平台适配       | MragApp               |
| MragApp           | mragapp.h/.cc          | 建库与问答流程协调           | 全部模块              |
| AppConfig         | config.h/.cc           | JSON 配置加载、缺省值填充    | nlohmann/json         |
| DocumentProcessor | document.h/.cc         | UTF-8 文档切分、章节识别     | Chunk                 |
| Chunk             | chunk.h/.cc            | 数据结构、二进制序列化       | —                     |
| VectorDatabase    | vectordatabase.h/.cc   | 向量存储、余弦相似度检索     | Chunk                 |
| LlamaModelBase    | llamamodel.h/.cc       | llama.cpp C API 的 RAII 封装 | llama.h               |
| EmbeddingEngine   | embeddingengine.h/.cc  | 文本向量化（MEAN Pooling）   | LlamaModelBase        |
| GenerationEngine  | generationengine.h/.cc | Prompt 组装、流式生成        | LlamaModelBase, Chunk |

### 数据流

```
建库流程 (--ingest):
  TXT文件[] -> DocumentProcessor -> Chunk[] -> EmbeddingEngine -> VectorDatabase -> .db文件
                                    ↑                          
                             (doc_name 标记出处，多文件建库时区分开每个chunk的出处)                 

问答流程 (--chat):
  用户问题 -> EmbeddingEngine -> 查询向量 -> VectorDatabase.search() -> Chunk[] -> GenerationEngine -> 流式回答
                                                                                        ↑
                                                                              (支持 /reload 热切换)
```

## 各模块职责说明

### 1. AppConfig（配置管理）

**文件**: `config.h` / `config.cc`

**头文件设计**：纯数据结构体，所有字段有合理默认值（确保配置文件缺失时程序可运行），提供唯一的静态工厂方法 `loadFromJson()`。字段按功能分组（模型、文档、检索、生成、嵌入），注释标明每个字段的用途。

**职责**：从 JSON 配置文件加载运行参数，字段缺失时保留编码默认值。使用 `nlohmann/json` 库解析，通过 `TRY_READ` 宏简化容错逻辑——若 JSON 中不存在某键则静默跳过，保留结构体默认值。

**关键字段**：

| 分组                   | 字段                                | 默认值                                       | 用途           |
| ---------------------- | ----------------------------------- | -------------------------------------------- | -------------- |
| models                 | emb_model_path                      | `./models/bge-small-zh-v1.5-f16.gguf`        | 嵌入模型路径   |
| models                 | gen_model_path                      | `./models/qwen2.5-1.5b-instruct-q4_k_m.gguf` | 生成模型路径   |
| models                 | n_gpu_layers                        | 99                                           | GPU 加速层数   |
| document               | chunk_size                          | 500                                          | 文档切分字节数 |
| document               | overlap_size                        | 50                                           | 重叠字节数     |
| retrieval              | top_k                               | 3                                            | 检索返回片段数 |
| generation             | temperature / top_k_sampler / top_p | 0.7 / 40 / 0.9                               | 采样参数       |
| generation             | max_output_tokens                   | 512                                          | 最大输出长度   |
| embedding / generation | n_ctx / n_batch / n_ubatch          | 见 config.json                               | 上下文配置     |

> **说明**：以上为代码层面的 fallback 默认值（配置文件缺失时使用）。项目提供的 `config.json` 中配置了不同的运行时值（chunk_size=800, overlap_size=100, top_k=5, temperature=0.1, top_k_sampler=20, top_p=0.5, max_output_tokens=400 等），配置文件存在时会覆盖上述编码默认值。

**设计要点**：
- 返回 `AppConfig` 值对象，利用 C++17 的 RVO（返回值优化）避免拷贝开销
- JSON 解析异常不中断程序，输出警告后使用默认值继续
- `TRY_READ` 宏通过 `do { ... } while(0)` 包裹以正确处理嵌套 `if` 场景

### 2. DocumentProcessor（文档处理）

**文件**: `document.h` / `document.cc`

**头文件设计**：公有接口仅 `processNovel()` 一个方法，接收文件路径、切分参数和可选的文档名。所有内部算法（章节检测、UTF-8 边界对齐、句末标点定位）均为 `private static` 方法，不暴露实现细节。`next_id_` 成员变量维护 Chunk 全局自增 ID。

**职责**：从 UTF-8 编码的 TXT 小说文件中读取内容，按章节切分为 Chunk 列表。

**核心流程**：
1. **二进制读取**：以 `std::ios::binary` 模式读入整个文件，避免 Windows 换行符转换
2. **清理换行**：`cleanLineEndings()` 遍历每个字符，丢弃 `\r`，保留 `\n`，对于linux系统，这个函数相当于无效函数，实现了程序对不同系统的兼容性
3. **章节识别**：`isChapterTitle()` 通过手动 UTF-8 字节匹配检测章节标题——
   - 英文章节：行首 7 字节为 `"Chapter"`
   - 中文章节：行首 3 字节为 `"第"`（0xE7 0xAC 0xAC），且前 30 字节内含 `"回"`/`"章"`/`"节"`/`"卷"` 的 UTF-8 序列
   - **不使用 `std::regex`**：因为MSVC 的 `std::regex` 不支持 UTF-8 中文字符，改用逐字节模式匹配保证跨平台兼容
4. **文本切分**：`splitIntoChunks()` 按 `chunk_size` 字节切分，通过 `nextUtf8Boundary()` 确保切割位置合法，通过 `alignToSentenceEnd()` 优先对齐到句末标点（`。！？`）或换行符
5. **Overlap 机制**：新块起始位置 = 当前结束位置 - `overlap_size`，避免关键信息被切断
6. **文档名标记**：多文档时 metadata 格式为 `[文档名] 章节名`以区分来自不同文档的chunk，单文档时仅保留章节名

**UTF-8 处理工具方法**：

| 方法                   | 功能                            |
| ---------------------- | ------------------------------- |
| `cleanLineEndings()`   | 移除 `\r`，保证跨平台换行一致   |
| `isChapterTitle()`     | 手动字节匹配识别章节，兼容 MSVC |
| `nextUtf8Boundary()`   | 定位合法 UTF-8 字符起始边界     |
| `alignToSentenceEnd()` | 寻找中文句末标点作为自然切割点  |
| `splitIntoChunks()`    | 按阈值切分 + overlap + 边界对齐 |

### 3. Chunk（数据结构）

**文件**: `chunk.h` / `chunk.cc`

**头文件设计**：使用 `struct` 而非 `class`，因为 Chunk 是纯数据载体——所有字段公有，无类不变量。显式声明默认构造/拷贝/移动操作，明确表达语义意图。提供 `serialize()` / `deserialize()` 方法实现二进制持久化。

| 字段      | 类型            | 说明                                                 |
| --------- | --------------- | ---------------------------------------------------- |
| id        | size_t          | 全局唯一递增 ID，由 DocumentProcessor::next_id_ 生成 |
| text      | string          | 文本内容                                             |
| metadata  | string          | 所属章节名（多文档时为 `[文档名] 章节名`）           |
| embedding | vector\<float\> | 向量表示，建库阶段由 EmbeddingEngine 填充            |

**序列化格式**：
```
id(uint64_t) -> text_len(uint64_t)+text -> meta_len(uint64_t)+metadata -> emb_dim(uint64_t)+float[]
```
`size_t` 统一转为 `uint64_t` 写入，保证 32/64 位平台兼容。

### 4. VectorDatabase（向量数据库）

**文件**: `vectordatabase.h` / `vectordatabase.cc`

**头文件设计**：提供 `insert()`（支持左值/右值/批量三种重载）、`search()`、`saveToDisk()` / `loadFromDisk()` 四个核心操作。`MAGIC` 和 `VERSION` 为 `static constexpr` 编译期常量。私有方法 `cosineSimilarity()` 为 `static`，因为它们不依赖实例状态。

**核心功能**：
- **insert()**：重载三个版本——`const Chunk&`（拷贝插入）、`Chunk&&`（移动插入）、`const vector<Chunk>&`（批量追加）
- **search(query_emb, top_k)**：使用 `std::priority_queue` 实现最小堆，堆顶为当前 top-k 中最小的余弦相似度，新 Chunk 相似度更大则替换堆顶。时间复杂度 O(n log k)，优于全排序的 O(n log n)
- **saveToDisk(path)**：二进制序列化，文件头包含魔数 `0x4D524147`（"MRAG"）和版本号 `1`，之后依次为 Chunk 数量和每个 Chunk 的序列化数据
- **loadFromDisk(path)**：校验文件头魔数和版本号，不匹配则返回 `false` 拒绝加载

**余弦相似度公式**：`cos(A,B) = A·B / (‖A‖ · ‖B‖)`。两个向量维度不一致或任一为零向量时返回 0。

### 5. LlamaModelBase（模型基类）

**文件**: `llamamodel.h` / `llamamodel.cc`

**头文件设计**：管理 `llama_model*`、`llama_context*`、`const llama_vocab*` 三个 C 指针的完整生命周期。
- **禁用拷贝**（`= delete`）：拷贝构造和赋值运算符显式删除，防止资源双重释放
- **允许移动**（`noexcept`）：移动构造和赋值实现三资源转移（model/ctx/vocab），源指针置空
- **访问器公开**：`model()` / `ctx()` / `vocab()` / `config()` / `mode()` 返回原始指针/引用
- **tokenize() 方法**：供子类复用，隐藏双次调用 `llama_tokenize` 的细节

**RAII 设计要点**：
- **构造函数**：根据 `ModelMode` 枚举（Embedding 或 Generation）加载模型、创建上下文、获取词表
  - Embedding 模式：`ctx_params.embeddings = true`，`pooling_type = LLAMA_POOLING_TYPE_MEAN`
  - Generation 模式：`ctx_params.embeddings = false`
- **析构函数**：先 `llama_free(ctx_)` 后 `llama_model_free(model_)`，释放顺序不可颠倒
- **移动语义**：实现五法则中的移动构造和移动赋值，析构时检查指针非空

### 6. EmbeddingEngine（向量嵌入引擎）

**文件**: `embeddingengine.h` / `embeddingengine.cc`

**头文件设计**：继承 `LlamaModelBase`，复用模型加载、RAII 释放和 tokenize 能力。仅暴露 `generateEmbedding()` 一个公有方法，隐藏 `n_embd_` 维度和 `sanitizeUtf8()` 实现细节。

**职责**：将文本转换为固定维度的向量嵌入，供检索使用。

`generateEmbedding(text)` 执行步骤：
1. **清理残缺 UTF-8**：`sanitizeUtf8()` 从末尾向前扫描，移除不完整的多字节序列
2. **Tokenize + 截断**：调用基类 `tokenize()`，截断至 `min(n_ctx, n_batch)`
3. **清空 KV Cache**：调用 `llama_memory_seq_rm()` 清除上一轮的序列缓存
4. **构造 Batch**：手动填写 `llama_batch` 的 token/pos/seq_id/logits，最后一个 token 的 logits 置 1
5. **推理**：`llama_decode()` 执行前向传播
6. **提取向量**：优先通过 `llama_get_embeddings_seq(ctx_, 0)` 获取序列嵌入（序列 ID=0），失败回退到 `llama_get_embeddings(ctx_)`
7. **返回**：拷贝 `n_embd_` 个 float 到 `vector<float>` 返回

### 7. GenerationEngine（生成推理引擎）

**文件**: `generationengine.h` / `generationengine.cc`

**头文件设计**：同样继承 `LlamaModelBase`。`generateStream()` 接受用户问题、检索到的 Chunk 列表和 `TokenCallback` 回调（用户自定义每个 token 的处理逻辑）。`formatContext()` 和 `buildPrompt()` 为 `private static`，不依赖实例状态。

**职责**：将检索到的上下文组装为 Prompt，调用生成模型完成 RAG 推理，流式输出回答。

`generateStream(query, chunks, on_token)` 执行步骤：
1. **清空 KV Cache**：`llama_memory_seq_rm()` 清除历史序列
2. **格式化上下文**：`formatContext()` 将每个 Chunk 格式为 `[参考片段 N，出自《章节名》]\n内容\n\n`，标记出处便于模型引用
3. **组装 Prompt**：`buildPrompt()` 使用 ChatML 格式组装 `system` 消息（含回答规则和示例）-> `user` 消息（含参考上下文和用户问题）-> `assistant` 起始标记
4. **Prompt Prefill**：所有 tokens 填入 batch，仅最后一个 token 的 logits 置 1
5. **Prefill Decode**：`llama_decode()` 一次性计算 prompt 的 KV Cache
6. **初始化采样链**：按顺序组装 `top_k -> top_p -> temperature -> dist`，`dist` 的随机种子固定保证可复现
7. **自回归生成循环**：采样 -> EOG 检测（`llama_vocab_is_eog`）-> token 解码为文本 -> 回调通知 -> 构造单 token batch -> decode -> 循环
8. **释放资源**：`llama_sampler_free(sampler)`

**Few-shot Prompt 设计**：在 system 消息中嵌入两个示例——一个有答案（展示如何引用原文），一个无答案（展示如何说"不知道"），引导小模型遵循正确的回答模式。

### 8. MragApp（应用主体）

**文件**: `mragapp.h` / `mragapp.cc`

**头文件设计**：`BackendGuard` 为私有嵌套结构体，在成员列表**最前声明**——利用 C++ 成员声明顺序决定构造/析构顺序的规则，保证 `llama_backend_init()` 最先调用、`llama_backend_free()` 最后调用。引擎用 `unique_ptr` 管理，支持按需创建和销毁（建库完成后释放嵌入引擎、热切换时重建引擎）。`AppConfig` 以值存储，避免悬空引用。

**职责**：协调各模块完成建库与问答两大流程。

**buildKnowledgeBase(txt_paths, db_path)**：
1. 加载配置
2. 逐文档切分（`DocumentProcessor::processNovel`），传入文档名标记出处
3. 合并所有 Chunk 到统一列表
4. 加载嵌入引擎（仅一次）
5. 逐块嵌入
6. 释放嵌入引擎
7. 插入数据库并序列化保存

**chatLoop(db_path)**：
1. 加载配置和数据库
2. 初始化嵌入引擎和生成引擎
3. 交互循环：读取用户输入 -> 处理命令 -> 嵌入问题 -> 检索 -> 流式生成

**支持的交互命令**：

| 命令      | 功能       | 说明                               |
| --------- | ---------- | ---------------------------------- |
| `/exit`   | 退出程序   | 等价 `/quit`                       |
| `/reload` | 配置热切换 | 重新加载 config.json，对比新旧差异 |
| `/config` | 显示配置   | 打印当前所有运行时参数             |

**配置热切换策略**：
- **即时生效**（无需重建引擎）：`top_k`、`temperature`、`top_p`、`top_k_sampler`、`max_output_tokens`——直接修改 `config_` 成员
- **需重建引擎**：模型路径、`n_gpu_layers`、上下文窗口参数（`n_ctx`/`n_batch`/`n_ubatch`）——调用 `emb_engine_.reset(new EmbeddingEngine(...))` 或 `gen_engine_.reset(new GenerationEngine(...))` 自动重建
- 切换时逐字段对比新旧值，仅打印有变化的项

### 9. main.cc（程序入口）

**文件**: `main.cc`

**头文件设计**：不提供头文件。作为程序入口，仅解析命令行参数并分发到 `MragApp` 的方法。`silenceLlamaLog` 为文件作用域的静态函数（内部链接），注册为 llama.cpp 日志回调以屏蔽底层输出。

**命令行接口**：

```bash
# Windows
.\build\bin\Release\mrag.exe --ingest <TXT1> [TXT2 ...] <DB>
.\build\bin\Release\mrag.exe --chat <DB>

# Linux
./build/bin/mrag --ingest <TXT1> [TXT2 ...] <DB>
./build/bin/mrag --chat <DB>
```

**关键实现细节**：
- **多文档参数解析**：`argv[2]` 到 `argv[argc-2]` 为 TXT 路径，`argv[argc-1]` 为数据库路径
- **Windows 控制台 UTF-8**：启动时调用 `SetConsoleOutputCP(CP_UTF8)` 和 `SetConsoleCP(CP_UTF8)`，解决中文乱码
- **管道输入检测**：`std::getline()` 返回 false 时（EOF/管道关闭）优雅退出
- 通过 `llama_log_set()` 注册空回调，屏蔽 llama.cpp 底层日志

## 内存安全管理

### RAII 资源生命周期

| 资源             | 管理方式                       | 获取                         | 释放                         |
| ---------------- | ------------------------------ | ---------------------------- | ---------------------------- |
| `llama_model*`   | LlamaModelBase::model_         | `llama_model_load_from_file` | `llama_model_free`           |
| `llama_context*` | LlamaModelBase::ctx_           | `llama_init_from_model`      | `llama_free`（先于 model）   |
| `llama_batch`    | 栈变量 + 立即释放              | `llama_batch_init`           | `llama_batch_free`           |
| `llama_sampler*` | 栈变量 + 立即释放              | `llama_sampler_chain_init`   | `llama_sampler_free`         |
| `llama_backend`  | BackendGuard                   | `llama_backend_init`         | `llama_backend_free`（最后） |
| EmbeddingEngine  | `unique_ptr<EmbeddingEngine>`  | `make_unique` / `reset`      | 自动析构                     |
| GenerationEngine | `unique_ptr<GenerationEngine>` | `make_unique` / `reset`      | 自动析构                     |

### 析构顺序保证

```
BackendGuard::~BackendGuard()          ← 最后：释放 llama 后端
  └── 在此之前，所有 unique_ptr 已析构
       └── GenerationEngine::~GenerationEngine()
            └── LlamaModelBase::~LlamaModelBase()
                 ├── llama_free(ctx_)        ← 先释放上下文
                 └── llama_model_free(model_) ← 后释放模型
       └── EmbeddingEngine::~EmbeddingEngine()
            └── LlamaModelBase::~LlamaModelBase()  (同上)
```

### 错误处理策略

| 场景                    | 处理方式                                        |
| ----------------------- | ----------------------------------------------- |
| 模型文件不存在          | 构造函数抛出 `std::runtime_error`，携带文件路径 |
| `llama_decode` 返回非零 | 输出错误码到 stderr，安全退出推理循环           |
| 数据库文件头校验失败    | 打印期望值 vs 实际值，`loadFromDisk` 返回 false |
| Prompt 超出上下文窗口   | 输出警告（含实际长度 vs 限制），跳过本次推理    |
| JSON 解析异常           | 捕获后输出警告，使用默认值继续运行              |
| 用户输入 EOF / 管道关闭 | `std::getline` 返回 false，优雅退出循环         |

## 关键设计决策

| 决策                                  | 理由                                                                                |
| ------------------------------------- | ----------------------------------------------------------------------------------- |
| 使用 C++17                            | 课程规格要求，提供 structured bindings、`if constexpr` 等特性                       |
| 继承而非组合（Engine 继承 ModelBase） | 复用 RAII 资源管理和 tokenize，减少代码重复                                         |
| `priority_queue` 最小堆实现检索       | O(n log k) 时间复杂度，优于全排序 O(n log n)                                        |
| ChatML Prompt 格式                    | 与 Qwen2.5 模型训练格式一致，效果最优                                               |
| 手动 UTF-8 字节匹配替代 `std::regex`  | MSVC 的 `std::regex` 不支持 UTF-8 中文字符，逐字节匹配保证 Windows/Linux 双平台兼容 |
| 热切换分层策略                        | 轻量参数立即生效（避免不必要的引擎重建），重量参数自动重建引擎                      |
| 二进制序列化使用 `uint64_t`           | 跨 32/64 位平台兼容，避免 `size_t` 大小不一致                                       |
| `#pragma once` 替代 include guard     | 课程规格要求，所有编译器均支持                                                      |
| 中文注释（每函数 ≤3 行）              | 课程规格要求                                                                        |
| Windows `SetConsoleOutputCP(CP_UTF8)` | 解决 Windows 终端 GBK 编码导致的中文乱码                                            |
| `/utf-8` MSVC 编译选项                | MSVC 默认不识别 UTF-8 源码，此标志强制以 UTF-8 编译                                 |

## 已知局限性

1. 仅支持 UTF-8 编码的 TXT 文件输入
2. 向量检索使用暴力余弦相似度（`O(n)` 每查询），数据量极大时可能较慢
3. ChatML Prompt 模板硬编码，切换非 Qwen 系列模型需调整
4. 个人测试时使用的小模型（1.5B）推理能力有限，跨片段推理准确率不足
5. Valgrind（含 3.24）不支持 llama.cpp 的 AVX-512 VNNI 指令，内存泄漏检测需使用 AddressSanitizer（`-fsanitize=address`），详见 README 故障排除节

## 加分项实现

| 功能                | 权重 | 实现要点                                                                           |
| ------------------- | ---- | ---------------------------------------------------------------------------------- |
| Valgrind 无内存泄漏 | +3   | WSL 环境编译 Debug 版，`valgrind --leak-check=full` 覆盖 help/ingest/chat 三条路径 |
| 配置热切换          | +3   | `/reload` 命令，轻量参数即时生效，重量参数自动重建引擎                             |
| 多文档建库          | +4   | `--ingest` 支持多个 TXT 文件，doc_name 自动提取并标记到 chunk metadata             |
