#pragma once

#include <string>
#include <vector>

/**
 * IEmbeddingEngine：嵌入引擎抽象接口
 * 定义文本→向量的契约，具体实现可替换（如切换嵌入模型、Mock 测试）
 */
class IEmbeddingEngine {
public:
    virtual ~IEmbeddingEngine() = default;

    /**
     * 将文本转换为向量嵌入
     * @param text 输入文本
     * @return 固定维度的 float 向量
     */
    virtual std::vector<float> generateEmbedding(const std::string &text) = 0;
};
