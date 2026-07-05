#include "llamamodel.h"

#include <stdexcept>
#include <iostream>

LlamaModelBase::LlamaModelBase(const std::string &model_path,
                               const std::shared_ptr<AppConfig> &config,
                               ModelMode mode) : config_(config), mode_(mode)
{
    // 加载模型参数
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = config->n_gpu_layers;

    // 加载模型权重
    model_ = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model_)
    {
        throw std::runtime_error("无法加载模型文件: " + model_path);
    }

    // 根据模式创建不同的上下文参数
    llama_context_params ctx_params = llama_context_default_params();

    if (mode == ModelMode::Embedding)
    {
        // 嵌入模式：启用 embeddings，使用 MEAN pooling
        // 注意：新版 llama.cpp 已移除 embeddings_only 字段，改用 llama_set_embeddings()
        ctx_params.embeddings = true;
        ctx_params.pooling_type = LLAMA_POOLING_TYPE_MEAN;
        ctx_params.n_ctx = static_cast<uint32_t>(config->emb_n_ctx);
        ctx_params.n_batch = static_cast<uint32_t>(config->emb_n_batch);
        ctx_params.n_ubatch = static_cast<uint32_t>(config->emb_n_ubatch);
    }
    else
    {
        // 生成模式：关闭 embeddings
        ctx_params.embeddings = false;
        ctx_params.n_ctx = static_cast<uint32_t>(config->gen_n_ctx);
        ctx_params.n_batch = static_cast<uint32_t>(config->gen_n_batch);
        ctx_params.n_ubatch = static_cast<uint32_t>(config->gen_n_ubatch);
    }

    // 创建推理上下文
    ctx_ = llama_init_from_model(model_, ctx_params);
    if (!ctx_)
    {
        llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("无法创建推理上下文: " + model_path);
    }

    // 获取词表
    vocab_ = llama_model_get_vocab(model_);
}

LlamaModelBase::~LlamaModelBase()
{
    // 析构顺序：先 ctx_ 后 model_（顺序不可颠倒）
    if (ctx_)
    {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_)
    {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

LlamaModelBase::LlamaModelBase(LlamaModelBase &&other) noexcept
    : model_(other.model_), ctx_(other.ctx_), vocab_(other.vocab_), config_(other.config_), mode_(other.mode_)
{
    other.model_ = nullptr;
    other.ctx_ = nullptr;
    other.vocab_ = nullptr;
}

LlamaModelBase &LlamaModelBase::operator=(LlamaModelBase &&other) noexcept
{
    if (this == &other)
        return *this;

    // 先释放自身资源
    if (ctx_)
    {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_)
    {
        llama_model_free(model_);
        model_ = nullptr;
    }

    // 转移所有权
    model_ = other.model_;
    ctx_ = other.ctx_;
    vocab_ = other.vocab_;
    config_ = other.config_;
    mode_ = other.mode_;

    // 源对象置空
    other.model_ = nullptr;
    other.ctx_ = nullptr;
    other.vocab_ = nullptr;

    return *this;
}

std::vector<llama_token> LlamaModelBase::tokenize(
    const std::string &text, bool add_special, bool parse_special) const
{

    // 第一次调用：获取 token 数量
    // 注意：新版 llama.cpp 返回值可能为负数（绝对值 = token 数量）
    int n_tokens = llama_tokenize(vocab_, text.c_str(),
                                  static_cast<int>(text.size()),
                                  nullptr, 0, add_special, parse_special);
    if (n_tokens < 0)
        n_tokens = -n_tokens;

    // 第二次调用：填充 token 数组
    std::vector<llama_token> tokens(static_cast<size_t>(n_tokens > 0 ? n_tokens : 0));
    if (n_tokens > 0)
    {
        int ret = llama_tokenize(vocab_, text.c_str(),
                                 static_cast<int>(text.size()),
                                 tokens.data(), n_tokens,
                                 add_special, parse_special);
        if (ret < 0)
            ret = -ret;
        if (ret > 0 && ret <= n_tokens)
        {
            tokens.resize(static_cast<size_t>(ret));
        }
    }
    return tokens;
}
