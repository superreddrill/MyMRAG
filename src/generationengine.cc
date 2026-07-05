#include "generationengine.h"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>

GenerationEngine::GenerationEngine(const std::shared_ptr<AppConfig> &config)
    : LlamaModelBase(config->gen_model_path, config, ModelMode::Generation)
{
}

std::string GenerationEngine::generateStream(
    const std::string &query,
    const std::vector<const Chunk *> &chunks,
    const TokenCallback &on_token)
{

    // 1. 清空 KV Cache（新版 API：通过 llama_get_memory 获取 memory 对象再清除）
    llama_memory_seq_rm(llama_get_memory(ctx_), 0, 0, -1);

    // 2. 格式化上下文字符串
    std::string context = formatContext(chunks);

    // 3. 组装 ChatML 格式 Prompt
    std::string prompt = buildPrompt(query, context);

    // 4. Tokenize 完整 Prompt
    std::vector<llama_token> prompt_tokens = tokenize(prompt, true, true);

    int n_ctx = config_->gen_n_ctx;
    if (static_cast<int>(prompt_tokens.size()) > n_ctx)
    {
        std::cerr << "[Generation] 警告：Prompt 长度 (" << prompt_tokens.size()
                  << ") 超出上下文窗口 (" << n_ctx << ")，跳过本次推理" << std::endl;
        return "";
    }

    int n_prompt_tokens = static_cast<int>(prompt_tokens.size());

    // 5. Prompt Prefill：全部 tokens 装 batch，仅最后一个开启 logits
    llama_batch batch = llama_batch_init(n_prompt_tokens, 0, 1);

    for (int i = 0; i < n_prompt_tokens; ++i)
    {
        batch.token[i] = prompt_tokens[static_cast<size_t>(i)];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_prompt_tokens - 1) ? 1 : 0;
    }
    batch.n_tokens = n_prompt_tokens;

    // 执行 prefill decode
    int ret = llama_decode(ctx_, batch);
    llama_batch_free(batch);

    if (ret != 0)
    {
        std::cerr << "[Generation] Prefill 阶段 llama_decode 失败，返回码: " << ret << std::endl;
        return "";
    }

    // 6. 初始化采样链：顺序 top_k -> top_p -> temperature -> dist
    llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
    sampler_params.no_perf = false;

    llama_sampler *sampler = llama_sampler_chain_init(sampler_params);
    if (!sampler)
    {
        std::cerr << "[Generation] 无法创建采样器链" << std::endl;
        return "";
    }

    // 按顺序添加采样器
    if (config_->top_k_sampler > 0)
    {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(config_->top_k_sampler));
    }
    if (config_->top_p > 0.0f && config_->top_p < 1.0f)
    {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(config_->top_p, 1));
    }
    if (config_->temperature > 0.0f)
    {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(config_->temperature));
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(114514));

    // 7. 自回归生成循环
    std::ostringstream full_response;
    int max_tokens = config_->max_output_tokens;
    int n_generated = 0;
    bool eog_reached = false;

    while (n_generated < max_tokens && !eog_reached)
    {
        // 采样下一个 token
        llama_token token_id = llama_sampler_sample(sampler, ctx_, -1);

        // 检测 EOG (End of Generation)
        if (llama_vocab_is_eog(vocab_, token_id))
        {
            eog_reached = true;
            break;
        }

        // 解码 token 为文本
        char token_text[256];
        int n_chars = llama_token_to_piece(vocab_, token_id,
                                           token_text, sizeof(token_text), 0, true);
        if (n_chars < 0)
        {
            std::cerr << "[Generation] Token 转文本失败: " << token_id << std::endl;
            break;
        }

        std::string token_str(token_text, static_cast<size_t>(n_chars));
        full_response << token_str;

        // 回调通知
        if (on_token)
        {
            on_token(token_str, false);
        }

        // 准备下一轮 batch：单 token
        llama_batch next_batch = llama_batch_init(1, 0, 1);
        next_batch.token[0] = token_id;
        next_batch.pos[0] = n_prompt_tokens + n_generated;
        next_batch.n_seq_id[0] = 1;
        next_batch.seq_id[0][0] = 0;
        next_batch.logits[0] = 1;
        next_batch.n_tokens = 1;

        ret = llama_decode(ctx_, next_batch);
        llama_batch_free(next_batch);

        if (ret != 0)
        {
            std::cerr << "[Generation] 推理循环中 decode 失败，返回码: " << ret << std::endl;
            break;
        }

        ++n_generated;
    }

    // 8. 释放采样器
    llama_sampler_free(sampler);

    // 最终回调
    if (on_token)
    {
        on_token("", true);
    }

    return full_response.str();
}

std::string GenerationEngine::formatContext(
    const std::vector<const Chunk *> &chunks)
{

    std::ostringstream oss;
    for (size_t i = 0; i < chunks.size(); ++i)
    {
        oss << "[参考片段 " << (i + 1) << "，出自《"
            << chunks[i]->metadata << "》]\n"
            << chunks[i]->text << "\n\n";
    }
    return oss.str();
}

std::string GenerationEngine::buildPrompt(
    const std::string &query, const std::string &context)
{

    std::ostringstream oss;
    oss << "<|im_start|>system\n"
        << "你是严谨的小说阅读助手。你**只能**根据 [参考上下文] 回答，禁止编造任何信息。\n"
        << "回答规则：\n"
        << "1. 先在参考上下文中找到与问题相关的具体原文\n"
        << "2. 引用原文关键句（用「」标注）\n"
        << "3. 基于引用给出简洁回答\n"
        << "4. 如果上下文中完全没有相关信息，回复\"根据当前片段无法得知\"\n"
        << "<|im_end|>\n"
        << "<|im_start|>user\n"
        << "示例 1 ——\n"
        << "[参考上下文]：\n"
        << "[参考片段 1，出自《第一回 宴桃园豪杰三结义》]\n"
        << "次日，于桃园中，备下乌牛白马祭礼等项，三人焚香再拜而说誓曰："
        << "\"念刘备、关羽、张飞，虽然异姓，既结为兄弟，则同心协力，救困扶危；"
        << "上报国家，下安黎庶。不求同年同月同日生，只愿同年同月同日死。\"\n"
        << "用户问题：刘备、关羽、张飞是在哪里结义的？\n"
        << "回答：刘备、关羽、张飞在「桃园」中结义（原文：「于桃园中，备下乌牛白马祭礼等项，三人焚香再拜而说誓」）。\n"
        << "<|im_end|>\n"
        << "<|im_start|>assistant\n"
        << "刘备、关羽、张飞在「桃园」中结义（原文：「于桃园中，备下乌牛白马祭礼等项，三人焚香再拜而说誓」）。\n"
        << "<|im_end|>\n"
        << "<|im_start|>user\n"
        << "示例 2 ——\n"
        << "[参考上下文]：\n"
        << "[参考片段 1，出自《第五回 发矫诏诸镇应曹公》]\n"
        << "曹操发檄文，十七路诸侯响应，袁绍为盟主，起兵讨伐董卓。\n"
        << "用户问题：赤壁之战发生在哪里？\n"
        << "回答：根据当前片段无法得知。\n"
        << "<|im_end|>\n"
        << "<|im_start|>assistant\n"
        << "根据当前片段无法得知。\n"
        << "<|im_end|>\n"
        << "<|im_start|>user\n"
        << "[参考上下文]：\n"
        << context << "\n"
        << "用户问题：" << query << "\n"
        << "<|im_end|>\n"
        << "<|im_start|>assistant\n";

    return oss.str();
}
