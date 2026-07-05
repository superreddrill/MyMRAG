#pragma once

#include "config.h"

#include <llama.h>
#include <memory>
#include <string>
#include <vector>

/**
 * 模型工作模式：嵌入 (Embedding) 或生成 (Generation)
 * 决定 llama_context 的初始化参数
 */
enum class ModelMode
{
    Embedding,
    Generation
};

/**
 * LlamaModelBase：遵循 RAII 原则管理 llama_model* 和 llama_context* 的完整生命周期
 * 构造函数加载模型并创建上下文，析构函数按正确顺序释放资源
 * 禁用拷贝，允许移动
 */
class LlamaModelBase
{
public:
    /**
     * 根据模式加载模型并创建推理上下文
     * @param model_path GGUF 模型文件路径
     * @param config 应用配置（决定上下文参数）
     * @param mode 嵌入模式或生成模式
     * @throws std::runtime_error 若模型文件不存在
     */
    LlamaModelBase(const std::string &model_path,
                   const std::shared_ptr<AppConfig> &config,
                   ModelMode mode);
    virtual ~LlamaModelBase();

    // 禁用拷贝
    LlamaModelBase(const LlamaModelBase &) = delete;
    LlamaModelBase &operator=(const LlamaModelBase &) = delete;

    // 允许移动
    LlamaModelBase(LlamaModelBase &&other) noexcept;
    LlamaModelBase &operator=(LlamaModelBase &&other) noexcept;

    // 访问器
    llama_model *model() const { return model_; }
    llama_context *ctx() const { return ctx_; }
    const llama_vocab *vocab() const { return vocab_; }
    const std::shared_ptr<AppConfig> &config() const { return config_; }
    ModelMode mode() const { return mode_; }

    /**
     * 工具方法：对文本进行 tokenize，返回 token 数组
     * 通过两次调用 llama_tokenize 获取精确 token 数
     */
    std::vector<llama_token> tokenize(const std::string &text,
                                      bool add_special,
                                      bool parse_special) const;

protected:
    llama_model *model_ = nullptr;
    llama_context *ctx_ = nullptr;
    const llama_vocab *vocab_ = nullptr;
    std::shared_ptr<AppConfig> config_;
    ModelMode mode_;
};
