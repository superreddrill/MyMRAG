#include "mragapp.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

/**
 * 注册空日志回调，屏蔽 llama.cpp 底层日志输出
 */
static void silenceLlamaLog(ggml_log_level, const char *, void *) {
    // 空实现：屏蔽底层日志
}

/**
 * 打印使用说明
 */
static void printUsage(const char *prog) {
    std::cout << "用法:\n"
              << "  离线建库（单文档）: " << prog << " --ingest <小说TXT路径> <输出数据库路径>\n"
              << "  离线建库（多文档）: " << prog << " --ingest <小说1.txt> <小说2.txt> ... <输出数据库路径>\n"
              << "  在线问答: " << prog << " --chat <数据库路径>\n"
              << "\n"
              << "示例:\n"
              << "  " << prog << " --ingest ./data/novel.txt ./data/novel.db\n"
              << "  " << prog << " --ingest ./data/三国.txt ./data/水浒.txt ./data/merged.db\n"
              << "  " << prog << " --chat ./data/novel.db\n";
}

int main(int argc, char *argv[]) {
#ifdef _WIN32
    // Windows 控制台默认 GBK，切换为 UTF-8 防止中文乱码
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    // 屏蔽 llama.cpp 底层日志
    llama_log_set(silenceLlamaLog, nullptr);

    // 检查命令行参数
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    try {
        MragApp app;
        std::shared_ptr<AppConfig> cfg = std::make_shared<AppConfig>(AppConfig::loadFromJson("config.json"));
        app.setEmbeddingEngine(std::make_unique<EmbeddingEngine>(cfg));
        app.setGenerationEngine(std::make_unique<GenerationEngine>(cfg));
        app.setConfig(cfg);
        if (std::strcmp(argv[1], "--ingest") == 0) {
            // 离线建库模式
            // 用法：--ingest <txt1> [txt2 ...] <db_path>
            // 至少需要 2 个额外参数（1 个 TXT + 1 个 DB）
            if (argc < 4) {
                std::cerr << "错误：--ingest 需要至少 <小说TXT路径> 和 <输出数据库路径> 两个参数。\n";
                printUsage(argv[0]);
                return 1;
            }

            // 收集所有 TXT 路径（argv[2] 到 argv[argc-2]），最后一个是 db 路径
            std::vector<std::string> txt_paths;
            for (int i = 2; i < argc - 1; ++i) {
                txt_paths.push_back(argv[i]);
            }
            const char *db_path = argv[argc - 1];

            app.buildKnowledgeBase(txt_paths, db_path);

        } else if (std::strcmp(argv[1], "--chat") == 0) {
            // 在线问答模式
            if (argc < 3) {
                std::cerr << "错误：--chat 需要 <数据库路径> 参数。\n";
                printUsage(argv[0]);
                return 1;
            }
            app.chatLoop(argv[2]);

        } else {
            std::cerr << "错误：未知参数 '" << argv[1] << "'。\n";
            printUsage(argv[0]);
            return 1;
        }
    } catch (const std::exception &e) {
        std::cerr << "\n[错误] " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
