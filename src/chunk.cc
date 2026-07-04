#include "chunk.h"
#include <cstring>

void Chunk::serialize(std::ofstream &out) const {
    // 写入 id（统一为 uint64_t 保证跨平台兼容）
    uint64_t id_u64 = static_cast<uint64_t>(id);
    out.write(reinterpret_cast<const char*>(&id_u64), sizeof(id_u64));

    // 写入 text 长度 + 内容
    uint64_t text_len = static_cast<uint64_t>(text.size());
    out.write(reinterpret_cast<const char*>(&text_len), sizeof(text_len));
    out.write(text.data(), static_cast<std::streamsize>(text.size()));

    // 写入 metadata 长度 + 内容
    uint64_t meta_len = static_cast<uint64_t>(metadata.size());
    out.write(reinterpret_cast<const char*>(&meta_len), sizeof(meta_len));
    out.write(metadata.data(), static_cast<std::streamsize>(metadata.size()));

    // 写入 embedding 维度 + 浮点数组
    uint64_t emb_dim = static_cast<uint64_t>(embedding.size());
    out.write(reinterpret_cast<const char*>(&emb_dim), sizeof(emb_dim));
    out.write(reinterpret_cast<const char*>(embedding.data()),
              static_cast<std::streamsize>(embedding.size() * sizeof(float)));
}

Chunk Chunk::deserialize(std::ifstream &in) {
    Chunk c;
    uint64_t buf = 0;

    // 读取 id
    in.read(reinterpret_cast<char*>(&buf), sizeof(buf));
    c.id = static_cast<size_t>(buf);

    // 读取 text
    in.read(reinterpret_cast<char*>(&buf), sizeof(buf));
    size_t text_len = static_cast<size_t>(buf);
    c.text.resize(text_len);
    in.read(c.text.data(), static_cast<std::streamsize>(text_len));

    // 读取 metadata
    in.read(reinterpret_cast<char*>(&buf), sizeof(buf));
    size_t meta_len = static_cast<size_t>(buf);
    c.metadata.resize(meta_len);
    in.read(c.metadata.data(), static_cast<std::streamsize>(meta_len));

    // 读取 embedding
    in.read(reinterpret_cast<char*>(&buf), sizeof(buf));
    size_t emb_dim = static_cast<size_t>(buf);
    c.embedding.resize(emb_dim);
    in.read(reinterpret_cast<char*>(c.embedding.data()),
            static_cast<std::streamsize>(emb_dim * sizeof(float)));

    return c;
}
