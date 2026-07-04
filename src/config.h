#pragma once

#include <cstddef>
#include <string>

/**
 * AppConfig 结构体：管理所有运行时参数
 * 支持从 config.json 加载，字段缺失时使用编码默认值
 */
struct AppConfig {
    // ---- 模型路径 ----
    std::string emb_model_path = "./models/bge-small-zh-v1.5-f16.gguf";
    std::string gen_model_path = "./models/qwen2.5-1.5b-instruct-q4_k_m.gguf";
    int         n_gpu_layers   = 99;

    // ---- 文档切分 ----
    size_t chunk_size   = 500;
    size_t overlap_size = 50;

    // ---- 检索参数 ----
    size_t top_k = 3;

    // ---- 生成模型上下文 ----
    int    gen_n_ctx           = 4096;
    int    gen_n_batch         = 4096;
    int    gen_n_ubatch        = 512;
    int    max_output_tokens   = 512;
    float  temperature         = 0.7f;
    int    top_k_sampler       = 40;
    float  top_p               = 0.9f;

    // ---- 嵌入模型上下文 ----
    int emb_n_ctx    = 512;
    int emb_n_batch  = 512;
    int emb_n_ubatch = 512;

    /**
     * 从 JSON 文件加载配置，文件不存在时全部使用默认值
     * @param path 配置文件路径
     * @return 加载后的 AppConfig 对象
     */
    static AppConfig loadFromJson(const std::string &path);
};
