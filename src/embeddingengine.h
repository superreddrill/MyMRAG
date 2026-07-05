#pragma once

#include "config.h"
#include "llamamodel.h"
#include "i_embedding_engine.h"
#include <vector>

/**
 * EmbeddingEngine：调用 Embedding 模型将文本转换为向量
 * 继承 LlamaModelBase 复用模型生命周期管理
 */
class EmbeddingEngine : public LlamaModelBase, public IEmbeddingEngine {
public:
    /**
     * 加载嵌入模型，自动设置 embeddings=true 和 MEAN pooling
     * @param config 应用配置（决定上下文参数和模型路径）
     */
    explicit EmbeddingEngine(const std::shared_ptr<AppConfig>
         &config);

    /**
     * 将文本转换为向量嵌入
     * @param text 输入文本
     * @return 长度为 n_embd 的 float 向量
     */
    std::vector<float> generateEmbedding(const std::string &text);
    virtual ~EmbeddingEngine() = default;
private:
    int n_embd_ = 0; // 模型嵌入维度

    /**
     * 原地清理文本末尾残缺的 UTF-8 序列（移除不完整的多字节字符）
     * @param text 输入文本，原地修改
     */
    static void sanitizeUtf8(std::string &text);
};
