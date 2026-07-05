#pragma once

#include "chunk.h"
#include "config.h"
#include "llamamodel.h"
#include "i_generation_engine.h"
#include <functional>
#include <string>
#include <vector>

/**
 * GenerationEngine：调用生成模型进行 RAG 推理的流式输出
 * 继承 LlamaModelBase 复用模型生命周期管理
 */

class GenerationEngine : public LlamaModelBase,public IGenerationEngine{
public:
    /**
     * 加载生成模型，自动设置 embeddings=false
     * @param config 应用配置（决定上下文参数和模型路径）
     */
    explicit GenerationEngine(const std::shared_ptr<AppConfig> &config);

    /**
     * 流式 RAG 推理：将检索到的 Chunk 组装为 Prompt，逐步生成回答
     * @param query 用户问题
     * @param chunks 检索到的相关 Chunk 列表
     * @param on_token 每生成一个 token 的回调
     * @return 完整的生成文本
     */
    std::string generateStream(const std::string &query,
                                const std::vector<const Chunk *> &chunks,
                                const TokenCallback &on_token = nullptr);
    virtual ~GenerationEngine() = default;
private:
    /**
     * 将 Chunk 列表格式化为带出处标注的上下文字符串
     */
    static std::string formatContext(const std::vector<const Chunk *> &chunks);

    /**
     * 组装 ChatML 格式的完整 Prompt
     */
    static std::string buildPrompt(const std::string &query,
                                    const std::string &context);
};
