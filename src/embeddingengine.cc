#include "embeddingengine.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

EmbeddingEngine::EmbeddingEngine(const std::shared_ptr<AppConfig> &config)
    : LlamaModelBase(config->emb_model_path, config, ModelMode::Embedding)
{

    // 获取嵌入维度
    n_embd_ = llama_model_n_embd(model_);
    if (n_embd_ <= 0)
    {
        throw std::runtime_error("嵌入模型 n_embd 无效: " + std::to_string(n_embd_));
    }
}

std::vector<float> EmbeddingEngine::generateEmbedding(const std::string &text)
{
    // 1. 拷贝后清理末尾残缺的 UTF-8 字节（不修改调用方原始文本）
    std::string clean_text(text);
    sanitizeUtf8(clean_text);
    if (clean_text.empty())
    {
        return std::vector<float>(static_cast<size_t>(n_embd_), 0.0f);
    }

    // 2. Tokenize，截断至 min(n_ctx, n_batch)
    std::vector<llama_token> tokens = tokenize(clean_text, true, false);
    int max_tokens = std::min(config_->emb_n_ctx, config_->emb_n_batch);
    if (static_cast<int>(tokens.size()) > max_tokens)
    {
        tokens.resize(static_cast<size_t>(max_tokens));
    }

    if (tokens.empty())
    {
        return std::vector<float>(static_cast<size_t>(n_embd_), 0.0f);
    }

    // 3. 清空 KV Cache（新版 API：通过 llama_get_memory 获取 memory 对象再清除）
    llama_memory_seq_rm(llama_get_memory(ctx_), 0, 0, -1);

    // 4. 手动构造 llama_batch
    int n_tokens = static_cast<int>(tokens.size());
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);

    for (int i = 0; i < n_tokens; ++i)
    {
        batch.token[i] = tokens[static_cast<size_t>(i)];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tokens - 1) ? 1 : 0;
    }
    batch.n_tokens = n_tokens;

    // 5. 执行推理
    int ret = llama_decode(ctx_, batch);
    llama_batch_free(batch);

    if (ret != 0)
    {
        std::cerr << "[Embedding] llama_decode 失败，返回码: " << ret << std::endl;
        return std::vector<float>(static_cast<size_t>(n_embd_), 0.0f);
    }

    // 6. 提取向量：优先使用 llama_get_embeddings_seq，失败回退
    std::vector<float> embedding(static_cast<size_t>(n_embd_));

    const float *emb_data = llama_get_embeddings_seq(ctx_, 0);
    if (!emb_data)
    {
        emb_data = llama_get_embeddings(ctx_);
    }

    if (emb_data)
    {
        std::copy(emb_data, emb_data + n_embd_, embedding.begin());
    }

    return embedding;
}

void EmbeddingEngine::sanitizeUtf8(std::string &text)
{
    // 从末尾扫描，定位合法的 UTF-8 字符边界
    size_t valid_end = text.size();
    while (valid_end > 0)
    {
        unsigned char c = static_cast<unsigned char>(text[valid_end - 1]);

        if ((c & 0x80) == 0)
        {
            break;
        }
        else if ((c & 0xE0) == 0xC0)
        {
            if (valid_end < text.size())
                break;
            --valid_end;
        }
        else if ((c & 0xF0) == 0xE0)
        {
            if (valid_end + 2 <= text.size())
                break;
            --valid_end;
        }
        else if ((c & 0xF8) == 0xF0)
        {
            if (valid_end + 3 <= text.size())
                break;
            --valid_end;
        }
        else
        {
            --valid_end;
        }
    }

    text.resize(valid_end);
}
