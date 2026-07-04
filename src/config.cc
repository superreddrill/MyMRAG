#include "config.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <iostream>

using json = nlohmann::json;

// 辅助宏：从 JSON 子对象安全读取字段，缺失则保留默认值
#define TRY_READ(obj, field, target)        \
    do {                                     \
        if ((obj).contains(#field)) {        \
            (obj).at(#field).get_to(target); \
        }                                    \
    } while (0)

AppConfig AppConfig::loadFromJson(const std::string &path) {
    AppConfig cfg;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        // 文件不存在：不报错，全部使用默认值
        std::cerr << "[Config] 配置文件 " << path
                  << " 未找到，使用默认配置" << std::endl;
        return cfg;
    }

    try {
        json j;
        ifs >> j;

        // 模型配置
        if (j.contains("models")) {
            auto &m = j["models"];
            TRY_READ(m, embedding, cfg.emb_model_path);
            TRY_READ(m, generation, cfg.gen_model_path);
            TRY_READ(m, n_gpu_layers, cfg.n_gpu_layers);
        }

        // 文档切分配置
        if (j.contains("document")) {
            auto &d = j["document"];
            TRY_READ(d, chunk_size, cfg.chunk_size);
            TRY_READ(d, overlap_size, cfg.overlap_size);
        }

        // 检索配置
        if (j.contains("retrieval")) {
            auto &r = j["retrieval"];
            TRY_READ(r, top_k, cfg.top_k);
        }

        // 生成模型上下文配置
        if (j.contains("generation")) {
            auto &g = j["generation"];
            TRY_READ(g, n_ctx, cfg.gen_n_ctx);
            TRY_READ(g, n_batch, cfg.gen_n_batch);
            TRY_READ(g, n_ubatch, cfg.gen_n_ubatch);
            TRY_READ(g, max_output_tokens, cfg.max_output_tokens);
            TRY_READ(g, temperature, cfg.temperature);
            TRY_READ(g, top_k, cfg.top_k_sampler);
            TRY_READ(g, top_p, cfg.top_p);
        }

        // 嵌入模型上下文配置
        if (j.contains("embedding")) {
            auto &e = j["embedding"];
            TRY_READ(e, n_ctx, cfg.emb_n_ctx);
            TRY_READ(e, n_batch, cfg.emb_n_batch);
            TRY_READ(e, n_ubatch, cfg.emb_n_ubatch);
        }
    } catch (const json::exception &e) {
        std::cerr << "[Config] JSON 解析错误: " << e.what()
                  << "，部分配置将使用默认值" << std::endl;
    }

    return cfg;
}

#undef TRY_READ
