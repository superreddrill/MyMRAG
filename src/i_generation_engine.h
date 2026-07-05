#pragma once

#include "chunk.h"

#include <functional>
#include <string>
#include <vector>

/// 流式生成回调：每生成一个 token 触发，is_final 表示是否最后一个
using TokenCallback = std::function<void(const std::string &token, bool is_final)>;

/**
 * IGenerationEngine：生成引擎抽象接口
 * 定义 Prompt→流式回答的契约，具体实现可替换（如切换模型、Mock 测试）
 */
class IGenerationEngine {
public:
    virtual ~IGenerationEngine() = default;

    /**
     * 流式 RAG 推理
     * @param query  用户问题
     * @param chunks 检索到的相关 Chunk 列表
     * @param on_token 每个 token 的回调
     * @return 完整回答文本
     */
    virtual std::string generateStream(
        const std::string &query,
        const std::vector<const Chunk *> &chunks,
        const TokenCallback &on_token = nullptr) = 0;
};
