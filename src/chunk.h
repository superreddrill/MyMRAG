#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

/**
 * Chunk 结构体：存储文档切分后的文本片段及其向量表示
 * 支持高效的移动语义和二进制序列化
 */
struct Chunk {
    size_t              id         = 0;   // 全局唯一递增 ID
    std::string         text;             // 文本内容
    std::string         metadata;         // 所属章节名
    std::vector<float>  embedding;        // 向量，建库阶段填充

    // 移动构造与赋值
    Chunk() = default;
    Chunk(Chunk&&) = default;
    Chunk& operator=(Chunk&&) = default;

    // 拷贝构造与赋值
    Chunk(const Chunk&) = default;
    Chunk& operator=(const Chunk&) = default;

    /**
     * 二进制序列化到输出流
     * 格式: id | text长度+内容 | metadata长度+内容 | embedding维度+浮点数组
     */
    void serialize(std::ofstream &out) const;

    /**
     * 从输入流反序列化构造 Chunk
     * 与 serialize() 格式严格对应
     */
    static Chunk deserialize(std::ifstream &in);
};
