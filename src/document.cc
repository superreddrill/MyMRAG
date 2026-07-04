#include "document.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>

std::vector<Chunk> DocumentProcessor::processNovel(const std::string &filepath,
                                                    size_t chunk_size,
                                                    size_t overlap_size,
                                                    const std::string &doc_name) {
    std::vector<Chunk> chunks;

    // 1. 读取整个文件
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("无法打开文件: " + filepath);
    }
    std::string content((std::istreambuf_iterator<char>(ifs)),
                         std::istreambuf_iterator<char>());
    ifs.close();

    // 2. 清理 Windows 换行符 \r
    content = cleanLineEndings(content);

    // 3. 逐行解析，识别章节标题
    std::istringstream stream(content);
    std::string line;
    std::string current_chapter = "前言"; // 第一个章节之前的默认章节名
    std::string chapter_buffer;           // 当前章节累积的文本

    // 辅助 lambda：给章节名加上文档名前缀，如 "[三国演义] 第一回..."
    auto makeMeta = [&doc_name](const std::string &chapter) -> std::string {
        if (doc_name.empty()) return chapter;
        return "[" + doc_name + "] " + chapter;
    };

    while (std::getline(stream, line)) {
        if (isChapterTitle(line)) {
            // 遇到新章节：先把上一章节的 buffer 切分成 Chunk
            if (!chapter_buffer.empty()) {
                auto chapter_chunks = splitIntoChunks(chapter_buffer, chunk_size,
                                                       overlap_size, makeMeta(current_chapter));
                chunks.insert(chunks.end(),
                              std::make_move_iterator(chapter_chunks.begin()),
                              std::make_move_iterator(chapter_chunks.end()));
                chapter_buffer.clear();
            }
            current_chapter = line;
        } else {
            chapter_buffer += line + "\n";
        }
    }

    // 4. 处理最后一个章节的残余文本
    if (!chapter_buffer.empty()) {
        auto chapter_chunks = splitIntoChunks(chapter_buffer, chunk_size,
                                               overlap_size, makeMeta(current_chapter));
        chunks.insert(chunks.end(),
                      std::make_move_iterator(chapter_chunks.begin()),
                      std::make_move_iterator(chapter_chunks.end()));
    }

    return chunks;
}

// 将一段文本按 chunk_size 切分，保证 UTF-8 边界，支持 overlap
std::vector<Chunk> DocumentProcessor::splitIntoChunks(
    const std::string &text, size_t chunk_size, size_t overlap_size,
    const std::string &chapter_name) {

    std::vector<Chunk> chunks;
    if (text.empty()) return chunks;

    size_t start = 0;
    while (start < text.size()) {
        // 计算本次切割的结束位置
        size_t end = start + chunk_size;
        if (end >= text.size()) {
            end = text.size();
        } else {
            // 保证 UTF-8 边界
            end = nextUtf8Boundary(text, end);
            // 尝试对齐到中文句末标点
            end = alignToSentenceEnd(text, end, start);
        }

        Chunk c;
        c.id       = next_id_++;
        c.text     = text.substr(start, end - start);
        c.metadata = chapter_name;
        chunks.push_back(std::move(c));

        if (end >= text.size()) break;

        // 下一个块的起始位置：当前 end 减去 overlap_size
        size_t next_start = (end > overlap_size) ? (end - overlap_size) : 0;
        // 确保 overlap 起点在 UTF-8 边界
        next_start = nextUtf8Boundary(text, next_start);
        // 确保前进（防止死循环）
        if (next_start <= start) {
            next_start = end;
        }
        start = next_start;
    }

    return chunks;
}

std::string DocumentProcessor::cleanLineEndings(const std::string &line) {
    std::string result;
    result.reserve(line.size());
    for (char c : line) {
        if (c != '\r') {
            result.push_back(c);
        }
    }
    return result;
}

bool DocumentProcessor::isChapterTitle(const std::string &line) {
    // 不用 std::regex，因为 MSVC 的 regex 不支持 UTF-8
    // 改用朴素的字符串匹配：检查行首是否为"第"并在前 30 字节内找到章节标记字

    if (line.empty()) return false;

    // 英文章节格式：Chapter 后跟数字
    if (line.size() >= 7 && line.substr(0, 7) == "Chapter") {
        return true;
    }

    // 中文章节格式：第 ? 回/章/节/卷
    // UTF-8 编码："第" = E7 AC AC, "回" = E5 9B 9E, "章" = E7 AB A0
    //              "节" = E8 8A 82,  "卷" = E5 8D B7
    // 检查行首是否是 UTF-8 编码的 "第"
    if (line.size() < 4) return false;  // "第" 是 3 字节 UTF-8，至少需要 3 字节

    // 验证行首是否是 "第" (0xE7 0xAC 0xAC)
    if (static_cast<unsigned char>(line[0]) != 0xE7 ||
        static_cast<unsigned char>(line[1]) != 0xAC ||
        static_cast<unsigned char>(line[2]) != 0xAC) {
        // 也可能是带 BOM 或空格开头的，检查前几个字节
        size_t start = 0;
        // 跳过行首空白和 BOM
        while (start < line.size() && (static_cast<unsigned char>(line[start]) <= 0x20 ||
               static_cast<unsigned char>(line[start]) == 0xEF)) {
            ++start;
        }
        if (start + 2 >= line.size()) return false;
        if (static_cast<unsigned char>(line[start])     != 0xE7 ||
            static_cast<unsigned char>(line[start + 1]) != 0xAC ||
            static_cast<unsigned char>(line[start + 2]) != 0xAC) {
            return false;
        }
    }

    // 在前 30 字节内搜索章节标记字
    size_t limit = (line.size() < 30) ? line.size() : 30;
    for (size_t i = 0; i + 2 < limit; ++i) {
        unsigned char b0 = static_cast<unsigned char>(line[i]);
        unsigned char b1 = static_cast<unsigned char>(line[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(line[i + 2]);

        // "回" U+56DE = E5 9B 9E
        if (b0 == 0xE5 && b1 == 0x9B && b2 == 0x9E) return true;
        // "章" U+7AE0 = E7 AB A0
        if (b0 == 0xE7 && b1 == 0xAB && b2 == 0xA0) return true;
        // "节" U+8282 = E8 8A 82
        if (b0 == 0xE8 && b1 == 0x8A && b2 == 0x82) return true;
        // "卷" U+5377 = E5 8D B7
        if (b0 == 0xE5 && b1 == 0x8D && b2 == 0xB7) return true;
    }
    return false;
}

size_t DocumentProcessor::nextUtf8Boundary(const std::string &text, size_t pos) {
    if (pos >= text.size()) return text.size();
    // 从 pos 向前找，直到遇到 UTF-8 起始字节
    // UTF-8 起始字节规则：0xxxxxxx 或 11xxxxxx
    // 续字节格式：10xxxxxx
    while (pos > 0) {
        unsigned char c = static_cast<unsigned char>(text[pos]);
        // 续字节 (10xxxxxx)，向前移动
        if ((c & 0xC0) == 0x80) {
            --pos;
        } else {
            break; // 已是字符起始位置
        }
    }
    return pos;
}

size_t DocumentProcessor::alignToSentenceEnd(const std::string &text,
                                              size_t pos, size_t search_start) {
    // 从句号附近向后查找中文句末标点或换行符
    // 搜索范围：从 search_start 到 pos 之间
    size_t search_pos = pos;
    // 限制搜索范围不超过 100 字节
    size_t limit = (search_start > pos - 100) ? search_start : (pos > 100 ? pos - 100 : 0);

    for (size_t i = search_pos; i > limit; --i) {
        // 确保在 UTF-8 边界
        size_t boundary = nextUtf8Boundary(text, i);
        if (boundary != i) continue;

        if (i < text.size()) {
            // 检查多字节中文字符
            // 中文字符的 UTF-8 编码为 3 字节，首字节 0xE0-0xEF
            if (i + 2 < text.size()) {
                unsigned char b0 = static_cast<unsigned char>(text[i]);
                unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
                unsigned char b2 = static_cast<unsigned char>(text[i + 2]);
                if ((b0 & 0xF0) == 0xE0 && (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                    // 这是一个 3 字节 UTF-8 字符，检查是否为句末标点
                    // Unicode: 。= U+3002, ！= U+FF01, ？= U+FF1F
                    // UTF-8 编码: 。= E3 80 82, ！= EF BC 81, ？= EF BC 9F
                    if ((b0 == 0xE3 && b1 == 0x80 && b2 == 0x82) ||  // 。
                        (b0 == 0xEF && b1 == 0xBC && b2 == 0x81) ||  // ！
                        (b0 == 0xEF && b1 == 0xBC && b2 == 0x9F)) {  // ？
                        return i + 3; // 返回标点后位置
                    }
                }
            }
            // 换行符也是自然切割点
            if (text[i] == '\n') {
                return i + 1;
            }
        }
    }
    return pos; // 未找到合适切割点，返回原始位置
}
