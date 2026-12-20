# RAG 个人学习助手

本地文档问答 + 资料整理 + 联网检索 + 英语学习，四合一。

把 PDF / Word / Markdown / TXT 丢进 `docs/`，点一下重建索引，就能基于自己的资料提问，答案带 `[1][2]` 引用可溯源。

## 四个功能

| 页面 | 能做什么 |
|---|---|
| **知识问答** | 基于本地文档回答，答案标注引用来源；资料不够可勾选「补充联网检索」 |
| **资料整理** | 对文档做摘要 / 提纲 / 关键要点 / 术语表 / 出思考题 |
| **联网检索** | 走智谱 web_search 查实时信息，AI 总结并标注来源 |
| **英语学习** | 单词、句子、段落的讲解：意思 / 语法 / 词汇 / 易错点 / 例句 |

## 技术栈

| 环节 | 方案 |
|---|---|
| 文档解析 | pypdf（PDF 按页）、python-docx（Word 含表格）、txt/md/csv/json |
| 切分 | 按空行分段 → 笔记式文件一行一条 → 超长段落按标点递归切 |
| 向量化 | **本地 fastembed + bge-small-zh-v1.5**（512 维，免费离线），可切智谱 embedding-3 |
| 向量库 | FAISS `IndexFlatL2` + `meta.json`（记录来源文件与页码） |
| 对话 | 智谱 glm-4-flash（可在 `.env` 换成 glm-4.5-air / glm-4.6v） |
| 联网 | 智谱 `web_search` 接口（search_std / search_pro） |
| 界面 | Gradio 6 |

## 快速开始

```bash
pip install -r requirements.txt

# 1. 把资料放进 docs/（支持 pdf docx md txt csv json）
# 2. 启动
python src/web_app.py        # http://127.0.0.1:7860
```

首次运行会自动下载本地向量模型（约 100MB，走 hf-mirror 镜像），之后离线可用。

**命令行版**：`python src/main.py`

## 配置

全部在 `.env`：

```ini
AI_API_KEY=你的智谱密钥

EMBEDDING_BACKEND=local      # local=本地模型（免费）；api=智谱 embedding-3（按量计费）
HF_ENDPOINT=https://hf-mirror.com
CHAT_MODEL=glm-4-flash       # 可换 glm-4.5-air（额度更多，效果更好）

DOCS_DIR=                    # 留空=项目下 docs/
CHUNK_SIZE=500
TOP_K=4
RETRIEVAL_THRESHOLD=0.48     # 调高更严格，调低更宽松
SEARCH_ENGINE=search_std
```

## 目录结构

```
docs/                      ← 你的资料放这里
src/
├─ config.py               集中配置
├─ loader.py               多格式加载 + 智能切分
├─ embedding.py            向量化（本地/在线二选一）
├─ store.py                FAISS 索引 + 元数据 + 检索
├─ llm.py                  对话模型 + 联网检索
├─ prompts.py              提示词模板
├─ local_embedding.py      本地向量模型封装
├─ web_app.py              Gradio 界面（四个标签页）
└─ main.py                 命令行版
vector_store/              自动生成：faiss.index + meta.json
vision.py                  小工具：调 glm-4.6v 识别图片
```

## 几个设计说明

**为什么用本地向量化**
智谱 `embedding-3` 按 tokens 计费，额度用完后返回 `429 / 1113`，整个系统就瘫了。本地 `bge-small-zh` 只要 100MB、CPU 几十毫秒一条、完全免费，教学和离线演示都合适。

**引用怎么做的**
每个片段入库时记住 `source`（相对路径）和 `page`（PDF 页码）。检索命中后按顺序编号，拼进提示词时写成 `[1] 来源：xxx.pdf 第3页`，要求模型回答时保留编号。界面右侧单独展示来源原文。

**切分策略**
- 空行分段，段内多行且每行较短 → 视为笔记，一行一条（知识库常见写法）
- 段落超长 → 按标点递归切，带重叠

这样既不会把 4 条独立知识并成 1 块，也不会把长段落切碎。

## 已知限制

- 扫描版 PDF（图片）无法提取文字，需要先 OCR
- 检索是纯向量召回，没有做关键词混合检索和重排序（后续可加）
- 没有评估集，准确率靠人工抽查