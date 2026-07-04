#include "mragapp.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

// BackendGuard：利用构造/析构顺序保证 llama.cpp 后端生命周期
MragApp::BackendGuard::BackendGuard() {
    llama_backend_init();
}

MragApp::BackendGuard::~BackendGuard() {
    llama_backend_free();
}

// 辅助：从路径中提取文件名（不含扩展名），用作文档名
static std::string extractDocName(const std::string &filepath) {
    // 找到最后一个路径分隔符
    auto pos = filepath.find_last_of("/\\");
    std::string filename = (pos == std::string::npos) ? filepath : filepath.substr(pos + 1);
    // 去掉扩展名
    auto dot = filename.rfind('.');
    if (dot != std::string::npos) {
        filename = filename.substr(0, dot);
    }
    return filename;
}

// 离线建库流程（支持多文档）
void MragApp::buildKnowledgeBase(const std::vector<std::string> &txt_paths,
                                  const std::string &db_path) {
    // 加载配置
    config_ = AppConfig::loadFromJson("config.json");

    std::cout << "========================================" << std::endl;
    std::cout << "  MRAG 离线建库模式" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "[配置] 文档数量: " << txt_paths.size() << std::endl;
    std::cout << "[配置] chunk_size: " << config_.chunk_size
              << ", overlap_size: " << config_.overlap_size << std::endl;

    std::vector<Chunk> all_chunks;

    // Step 1: 逐文档切分
    for (size_t di = 0; di < txt_paths.size(); ++di) {
        const std::string &txt_path = txt_paths[di];
        std::string doc_name = extractDocName(txt_path);

        std::cout << "\n[Step 1." << (di + 1) << "/" << txt_paths.size()
                  << "] 正在切分文档: " << doc_name << std::endl;

        std::vector<Chunk> chunks = doc_proc_.processNovel(
            txt_path, config_.chunk_size, config_.overlap_size, doc_name);
        std::cout << "   切分完成，共 " << chunks.size() << " 个 Chunk" << std::endl;

        // 合并到总列表
        all_chunks.insert(all_chunks.end(),
                          std::make_move_iterator(chunks.begin()),
                          std::make_move_iterator(chunks.end()));
    }

    std::cout << "\n[汇总] 全部文档切分完成，共 " << all_chunks.size() << " 个 Chunk" << std::endl;

    // Step 2: 初始化嵌入引擎（只加载一次，所有文档共用）
    std::cout << "[Step 2/4] 正在加载嵌入模型: " << config_.emb_model_path << std::endl;
    emb_engine_.reset(new EmbeddingEngine(config_));
    std::cout << "  嵌入模型加载完成" << std::endl;

    // Step 3: 逐块嵌入
    std::cout << "[Step 3/4] 正在生成向量嵌入..." << std::endl;
    for (size_t i = 0; i < all_chunks.size(); ++i) {
        all_chunks[i].embedding = emb_engine_->generateEmbedding(all_chunks[i].text);

        // 进度输出
        if ((i + 1) % 50 == 0 || i == all_chunks.size() - 1) {
            std::cout << "  已处理 " << (i + 1) << "/" << all_chunks.size() << " 个 Chunk"
                      << std::endl;
        }
    }

    // 释放嵌入引擎（后续不再需要）
    emb_engine_.reset();

    // Step 4: 插入向量数据库并保存
    std::cout << "[Step 4/4] 正在保存数据库: " << db_path << std::endl;
    db_.insert(all_chunks);
    if (!db_.saveToDisk(db_path)) {
        throw std::runtime_error("数据库保存失败: " + db_path);
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "  建库完成！共 " << all_chunks.size() << " 个 Chunk 已保存。" << std::endl;
    std::cout << "  数据库路径: " << db_path << std::endl;
    std::cout << "========================================" << std::endl;
}

// 在线问答流程（支持 /reload 热切换配置）
void MragApp::chatLoop(const std::string &db_path) {
    // 加载配置
    config_ = AppConfig::loadFromJson("config.json");

    std::cout << "========================================" << std::endl;
    std::cout << "  MRAG 在线问答模式" << std::endl;
    std::cout << "========================================" << std::endl;

    // 加载向量数据库
    std::cout << "[初始化] 正在加载数据库: " << db_path << std::endl;
    if (!db_.loadFromDisk(db_path)) {
        throw std::runtime_error("数据库加载失败: " + db_path);
    }
    std::cout << "[初始化] 数据库加载完成，共 " << db_.size() << " 个 Chunk" << std::endl;

    // 初始化嵌入引擎
    std::cout << "[初始化] 正在加载嵌入模型: " << config_.emb_model_path << std::endl;
    emb_engine_.reset(new EmbeddingEngine(config_));
    std::cout << "[初始化] 嵌入模型加载完成" << std::endl;

    // 初始化生成引擎
    std::cout << "[初始化] 正在加载生成模型: " << config_.gen_model_path << std::endl;
    gen_engine_.reset(new GenerationEngine(config_));
    std::cout << "[初始化] 生成模型加载完成" << std::endl;

    std::cout << "\n========================================" << std::endl;
    std::cout << "  命令:" << std::endl;
    std::cout << "    输入问题 -- 检索 + 生成回答" << std::endl;
    std::cout << "    /reload  -- 热切换配置（重新加载 config.json）" << std::endl;
    std::cout << "    /config  -- 显示当前配置" << std::endl;
    std::cout << "    /exit    -- 退出" << std::endl;
    std::cout << "========================================" << std::endl;

    // 交互循环
    std::string query;
    while (true) {
        std::cout << "\n[用户] ";
        if (!std::getline(std::cin, query)) {
            // stdin 关闭（管道输入结束或 EOF），退出循环
            std::cout << std::endl;
            break;
        }

        if (query.empty()) continue;

        // ---- 内置命令处理 ----
        if (query == "/exit") {
            std::cout << "再见！" << std::endl;
            break;
        }

        if (query == "/reload") {
            std::cout << "[热切换] 正在重新加载 config.json..." << std::endl;

            AppConfig new_cfg = AppConfig::loadFromJson("config.json");

            // —— 对比新旧配置，分类处理 ——
            bool need_rebuild_emb = false;
            bool need_rebuild_gen = false;
            int hot_count = 0;

            // 模型路径变更，需要重建引擎
            if (new_cfg.emb_model_path != config_.emb_model_path) {
                std::cout << "  嵌入模型路径变更: " << new_cfg.emb_model_path << std::endl;
                need_rebuild_emb = true;
            }
            if (new_cfg.gen_model_path != config_.gen_model_path) {
                std::cout << "  生成模型路径变更: " << new_cfg.gen_model_path << std::endl;
                need_rebuild_gen = true;
            }
            if (new_cfg.n_gpu_layers != config_.n_gpu_layers) {
                std::cout << "  n_gpu_layers 变更: " << new_cfg.n_gpu_layers << std::endl;
                need_rebuild_emb = true;
                need_rebuild_gen = true;
            }

            // 上下文窗口变更, 需要重建引擎
            if (new_cfg.emb_n_ctx   != config_.emb_n_ctx   ||
                new_cfg.emb_n_batch != config_.emb_n_batch ||
                new_cfg.emb_n_ubatch!= config_.emb_n_ubatch) {
                std::cout << "  嵌入上下文参数变更，需重建嵌入引擎" << std::endl;
                need_rebuild_emb = true;
            }
            if (new_cfg.gen_n_ctx   != config_.gen_n_ctx   ||
                new_cfg.gen_n_batch != config_.gen_n_batch ||
                new_cfg.gen_n_ubatch!= config_.gen_n_ubatch) {
                std::cout << "  生成上下文参数变更，需重建生成引擎" << std::endl;
                need_rebuild_gen = true;
            }

            // 热切换生效的参数
            if (new_cfg.top_k != config_.top_k) {
                std::cout << "   top_k: " << config_.top_k << " -> " << new_cfg.top_k << std::endl;
                config_.top_k = new_cfg.top_k;
                ++hot_count;
            }
            if (new_cfg.max_output_tokens != config_.max_output_tokens) {
                std::cout << "   max_output_tokens: " << config_.max_output_tokens
                          << " -> " << new_cfg.max_output_tokens << std::endl;
                config_.max_output_tokens = new_cfg.max_output_tokens;
                ++hot_count;
            }
            if (new_cfg.temperature != config_.temperature) {
                std::cout << "   temperature: " << config_.temperature
                          << " -> " << new_cfg.temperature << std::endl;
                config_.temperature = new_cfg.temperature;
                ++hot_count;
            }
            if (new_cfg.top_k_sampler != config_.top_k_sampler) {
                std::cout << "   top_k_sampler: " << config_.top_k_sampler
                          << " -> " << new_cfg.top_k_sampler << std::endl;
                config_.top_k_sampler = new_cfg.top_k_sampler;
                ++hot_count;
            }
            if (new_cfg.top_p != config_.top_p) {
                std::cout << "   top_p: " << config_.top_p
                          << " -> " << new_cfg.top_p << std::endl;
                config_.top_p = new_cfg.top_p;
                ++hot_count;
            }

            // 重建需要重建的引擎
            if (need_rebuild_emb) {
                std::cout << "   正在重建嵌入引擎..." << std::endl;
                config_.emb_model_path = new_cfg.emb_model_path;
                config_.emb_n_ctx      = new_cfg.emb_n_ctx;
                config_.emb_n_batch    = new_cfg.emb_n_batch;
                config_.emb_n_ubatch   = new_cfg.emb_n_ubatch;
                config_.n_gpu_layers   = new_cfg.n_gpu_layers;
                emb_engine_.reset(new EmbeddingEngine(config_));
                std::cout << "   嵌入引擎重建完成" << std::endl;
            }
            if (need_rebuild_gen) {
                std::cout << "   正在重建生成引擎..." << std::endl;
                config_.gen_model_path = new_cfg.gen_model_path;
                config_.gen_n_ctx      = new_cfg.gen_n_ctx;
                config_.gen_n_batch    = new_cfg.gen_n_batch;
                config_.gen_n_ubatch   = new_cfg.gen_n_ubatch;
                if (!need_rebuild_emb) {
                    config_.n_gpu_layers = new_cfg.n_gpu_layers;
                }
                gen_engine_.reset(new GenerationEngine(config_));
                std::cout << "   生成引擎重建完成" << std::endl;
            }

            if (hot_count == 0 && !need_rebuild_emb && !need_rebuild_gen) {
                std::cout << "   配置无变化" << std::endl;
            } else {
                std::cout << "   热切换完成（" << hot_count << " 个参数即时生效";
                if (need_rebuild_emb || need_rebuild_gen) {
                    std::cout << "，引擎已重建";
                }
                std::cout << "）" << std::endl;
            }
            continue;
        }

        if (query == "/config") {
            std::cout << "\n========== 当前配置 ==========" << std::endl;
            std::cout << "  嵌入模型: " << config_.emb_model_path << std::endl;
            std::cout << "  生成模型: " << config_.gen_model_path << std::endl;
            std::cout << "  n_gpu_layers: " << config_.n_gpu_layers << std::endl;
            std::cout << "  chunk_size / overlap_size: "
                      << config_.chunk_size << " / " << config_.overlap_size << std::endl;
            std::cout << "  top_k (检索): " << config_.top_k << std::endl;
            std::cout << "  max_output_tokens: " << config_.max_output_tokens << std::endl;
            std::cout << "  temperature / top_k_sampler / top_p: "
                      << config_.temperature << " / " << config_.top_k_sampler
                      << " / " << config_.top_p << std::endl;
            std::cout << "  嵌入上下文: ctx=" << config_.emb_n_ctx
                      << " batch=" << config_.emb_n_batch
                      << " ubatch=" << config_.emb_n_ubatch << std::endl;
            std::cout << "  生成上下文: ctx=" << config_.gen_n_ctx
                      << " batch=" << config_.gen_n_batch
                      << " ubatch=" << config_.gen_n_ubatch << std::endl;
            std::cout << "===============================" << std::endl;
            continue;
        }

        // Step 1: 嵌入用户问题
        std::vector<float> query_emb = emb_engine_->generateEmbedding(query);

        // Step 2: 检索相关 Chunk
        std::vector<const Chunk *> results = db_.search(query_emb, config_.top_k);

        if (results.empty()) {
            std::cout << "[系统] 未找到相关片段，请尝试换个问题。" << std::endl;
            continue;
        }

        std::cout << "[检索] 找到 " << results.size() << " 个相关片段：\n";
        for (size_t i = 0; i < results.size(); ++i) {
            std::cout << "──────────────────────────────────────\n";
            std::cout << "  [" << (i + 1) << "] 出自《" << results[i]->metadata << "》\n";
            // 打印前 100 字，便于验收时检查检索结果合理性
            std::string preview = results[i]->text.substr(0, 100);
            // 截断到最后一个完整 UTF-8 字符边界
            while (!preview.empty() && (static_cast<unsigned char>(preview.back()) & 0xC0) == 0x80) {
                preview.pop_back();
            }
            std::cout << "  " << preview;
            if (results[i]->text.size() > 100) std::cout << "...";
            std::cout << std::endl;
        }
        std::cout << "──────────────────────────────────────" << std::endl;

        // Step 3: 流式生成回答
        std::cout << "[助手] ";
        std::cout.flush();

        std::string full_answer = gen_engine_->generateStream(
            query, results,
            [](const std::string &token, bool is_final) {
                if (!is_final) {
                    std::cout << token << std::flush;
                }
            });

        std::cout << std::endl;
    }
}
