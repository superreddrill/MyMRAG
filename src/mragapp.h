#pragma once

#include "chunk.h"
#include "config.h"
#include "document.h"
#include "embeddingengine.h"
#include "generationengine.h"
#include "vectordatabase.h"

#include <memory>
#include <string>

/**
 * MragApp：系统应用主体，协调各模块完成建库与问答两大流程
 * BackendGuard 利用 C++ 构造/析构顺序保证 llama_backend 正确初始化与释放
 */
class MragApp
{
public:
    MragApp() = default;
    ~MragApp() = default;

    /**
     * 离线建库：切分小说 -> 逐块嵌入 -> 插入数据库 -> 持久化
     * 支持多文档：所有 TXT 文件的 Chunk 合并存入同一个数据库
     * @param txt_paths 小说 TXT 文件路径列表
     * @param db_path 输出数据库文件路径
     */
    void buildKnowledgeBase(const std::vector<std::string> &txt_paths,
                            const std::string &db_path);

    /**
     * 在线问答：加载数据库 -> 循环读取问题 -> 嵌入问题 -> 检索 -> 生成回答
     * 支持 /reload 热切换配置、/exit 退出
     * @param db_path 数据库文件路径
     */
    void chatLoop(const std::string &db_path);
    void setEmbeddingEngine(std::unique_ptr<IEmbeddingEngine> engine);
    void setGenerationEngine(std::unique_ptr<IGenerationEngine> engine);
    void setConfig(std::shared_ptr<AppConfig> cfg);
private:
    // BackendGuard 必须在成员列表最前声明，保证最先构造、最后析构
    struct BackendGuard
    {
        BackendGuard();
        ~BackendGuard();
    };
    BackendGuard backend_guard_;
    std::shared_ptr<AppConfig> config_;
    std::unique_ptr<IEmbeddingEngine> emb_engine_;
    std::unique_ptr<IGenerationEngine> gen_engine_;
    DocumentProcessor doc_proc_;
    VectorDatabase db_;
};
