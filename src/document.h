#pragma once

#include "chunk.h"

#include <cstddef>
#include <string>
#include <vector>

/**
 * DocumentProcessor：读取 UTF-8 小说 TXT 文件，按章节切分为 Chunk 列表
 * 所有切割保证 UTF-8 合法性，支持 overlap 机制
 */
class DocumentProcessor {
public:
    /**
     * 处理小说文件：读取 -> 识别章节 -> 按阈值切分 -> 生成 Chunk 列表
     * @param filepath 小说 TXT 文件路径
     * @param chunk_size 每个 Chunk 的目标字节数
     * @param overlap_size overlap 区域的字节数
     * @param doc_name 文档名称（多文档时用于区分出处），为空则不加前缀
     * @return 切分完成的 Chunk 列表
     */
    std::vector<Chunk> processNovel(const std::string &filepath,
                                    size_t chunk_size,
                                    size_t overlap_size,
                                    const std::string &doc_name = "");

private:
    size_t next_id_ = 0; // 全局递增 ID 计数器

    // 清理 Windows 换行符 \r
    static std::string cleanLineEndings(const std::string &line);

    // 判断一行是否为章节标题
    static bool isChapterTitle(const std::string &line);

    /**
     * 找到给定位置之后第一个合法的 UTF-8 字符边界
     * 若 pos 位于多字节字符中间，则向后移动至下一个字符起始位置
     */
    static size_t nextUtf8Boundary(const std::string &text, size_t pos);

    /**
     * 找到中文句末标点（。！？）或换行符作为更自然的切割点
     * 从 pos 向前搜索，若找到则返回标点后一位，否则返回原始 pos
     */
    static size_t alignToSentenceEnd(const std::string &text, size_t pos,
                                     size_t search_start);

    /**
     * 将一段文本按 chunk_size 切分为 Chunk 列表
     * 保证 UTF-8 边界对齐和句末标点切割
     */
    std::vector<Chunk> splitIntoChunks(const std::string &text,
                                       size_t chunk_size,
                                       size_t overlap_size,
                                       const std::string &chapter_name);
};
