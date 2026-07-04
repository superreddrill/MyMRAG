#include "vectordatabase.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

void VectorDatabase::insert(const Chunk &chunk) {
    chunks_.push_back(chunk);
}

void VectorDatabase::insert(Chunk &&chunk) {
    chunks_.push_back(std::move(chunk));
}

void VectorDatabase::insert(const std::vector<Chunk> &chunks) {
    chunks_.insert(chunks_.end(), chunks.begin(), chunks.end());
}

std::vector<const Chunk *> VectorDatabase::search(
    const std::vector<float> &query_emb, size_t top_k) const {

    if (chunks_.empty() || top_k == 0) return {};

    // 最小堆：(余弦相似度, Chunk指针)
    // 堆顶为当前 top_k 中最小的，新元素若更大则替换
    using HeapEntry = std::pair<float, const Chunk *>;
    auto cmp = [](const HeapEntry &a, const HeapEntry &b) {
        return a.first > b.first; // 最小堆
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, decltype(cmp)> min_heap(cmp);

    for (const auto &chunk : chunks_) {
        if (chunk.embedding.empty()) continue;
        float sim = cosineSimilarity(query_emb, chunk.embedding);

        if (min_heap.size() < top_k) {
            min_heap.emplace(sim, &chunk);
        } else if (sim > min_heap.top().first) {
            min_heap.pop();
            min_heap.emplace(sim, &chunk);
        }
    }

    // 从堆中取出结果，按相似度降序排列
    std::vector<const Chunk *> results;
    results.reserve(min_heap.size());
    while (!min_heap.empty()) {
        results.push_back(min_heap.top().second);
        min_heap.pop();
    }
    std::reverse(results.begin(), results.end());
    return results;
}

bool VectorDatabase::saveToDisk(const std::string &path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "[VectorDB] 无法创建数据库文件: " << path << std::endl;
        return false;
    }

    // 写入文件头：魔数 + 版本号
    out.write(reinterpret_cast<const char *>(&MAGIC), sizeof(MAGIC));
    out.write(reinterpret_cast<const char *>(&VERSION), sizeof(VERSION));

    // 写入 Chunk 数量
    uint64_t count = static_cast<uint64_t>(chunks_.size());
    out.write(reinterpret_cast<const char *>(&count), sizeof(count));

    // 写入每个 Chunk
    for (const auto &c : chunks_) {
        c.serialize(out);
    }

    out.close();
    std::cout << "[VectorDB] 数据库已保存到 " << path
              << "（共 " << chunks_.size() << " 个 Chunk）" << std::endl;
    return true;
}

bool VectorDatabase::loadFromDisk(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "[VectorDB] 无法打开数据库文件: " << path << std::endl;
        return false;
    }

    // 校验文件头魔数
    uint32_t magic = 0;
    in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    if (magic != MAGIC) {
        std::cerr << "[VectorDB] 文件魔数不匹配！"
                  << " 期望: 0x" << std::hex << MAGIC
                  << "，实际: 0x" << magic << std::dec << std::endl;
        return false;
    }

    // 校验版本号
    uint32_t version = 0;
    in.read(reinterpret_cast<char *>(&version), sizeof(version));
    if (version != VERSION) {
        std::cerr << "[VectorDB] 文件版本不匹配！"
                  << " 期望: " << VERSION << "，实际: " << version << std::endl;
        return false;
    }

    // 读取 Chunk 数量
    uint64_t count = 0;
    in.read(reinterpret_cast<char *>(&count), sizeof(count));

    // 读取每个 Chunk
    chunks_.clear();
    chunks_.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        chunks_.push_back(Chunk::deserialize(in));
    }

    in.close();
    std::cout << "[VectorDB] 数据库已加载自 " << path
              << "（共 " << chunks_.size() << " 个 Chunk）" << std::endl;
    return true;
}

float VectorDatabase::cosineSimilarity(const std::vector<float> &a,
                                        const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return 0.0f;

    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (size_t i = 0; i < a.size(); ++i) {
        dot    += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    if (denom < 1e-10f) return 0.0f;
    return dot / denom;
}

