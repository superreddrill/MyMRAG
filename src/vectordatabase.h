#pragma once

#include "chunk.h"

#include <cstddef>
#include <cstdint>
#include <queue>
#include <string>
#include <vector>

/**
 * VectorDatabase：存储 Chunk 向量，支持余弦相似度检索和二进制持久化
 * 文件头包含魔数 (0x4D524147) 和版本号用于校验
 */
class VectorDatabase {
public:
    static constexpr uint32_t MAGIC   = 0x4D524147; // "MRAG"
    static constexpr uint32_t VERSION = 1;

    VectorDatabase() = default;

    // 单条插入
    void insert(const Chunk &chunk);
    void insert(Chunk &&chunk);

    // 批量插入
    void insert(const std::vector<Chunk> &chunks);

    /**
     * 余弦相似度检索：返回与 query_emb 最相似的 top_k 个 Chunk
     * 使用最小堆实现 O(n log k) 复杂度
     */
    std::vector<const Chunk *> search(const std::vector<float> &query_emb,
                                       size_t top_k) const;

    /**
     * 二进制序列化到磁盘
     * 格式：魔数(4B) | 版本(4B) | Chunk数量 | Chunk列表...
     */
    bool saveToDisk(const std::string &path) const;

    /**
     * 从磁盘加载，校验文件头
     * @return true 加载成功，false 文件错误或校验失败
     */
    bool loadFromDisk(const std::string &path);

    // 访问器
    size_t size() const { return chunks_.size(); }
    bool   empty() const { return chunks_.empty(); }
    const std::vector<Chunk> &chunks() const { return chunks_; }

private:
    std::vector<Chunk> chunks_;

    // 计算两个向量的余弦相似度
    static float cosineSimilarity(const std::vector<float> &a,
                                   const std::vector<float> &b);
};
