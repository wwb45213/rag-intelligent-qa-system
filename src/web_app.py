"""RAG 个人学习助手 · 网页版

四个页面：
  1. 知识问答 —— 检索本地文档，答案带 [1][2] 引用
  2. 资料整理 —— 对文档做摘要/提纲/要点/术语表/出题
  3. 联网检索 —— 走智谱 web_search 查实时信息
  4. 英语学习 —— 语法讲解、词汇辨析、造句
"""
import os

import gradio as gr

import config
import llm
import prompts
import store as store_mod


# ---------------- 启动：加载或构建索引 ----------------
def ensure_index(force=False):
    if not force and store_mod.store.load():
        st = store_mod.store.stats()
        return f"已加载索引：{st['chunks']} 个片段，来自 {len(st['sources'])} 个文件"
    try:
        result = store_mod.build_index()
        return (
            f"已构建索引：{result['chunks']} 个片段（{result['dim']} 维），"
            f"来自 {len(result['files'])} 个文件"
        )
    except Exception as e:
        return f"索引构建失败：{e}"


INIT_MSG = ensure_index()


# ---------------- 1. 知识问答 ----------------
def answer_question(question, use_web):
    question = (question or "").strip()
    if not question:
        return "请先输入问题。", ""

    if not store_mod.store.loaded():
        return "知识库还没建好，请到「知识库」页点重建索引。", ""

    hits = store_mod.store.search(question)
    context, refs = store_mod.build_citation_block(hits)

    web_block = ""
    try:
        if use_web:
            results = llm.web_search(question)
            web_block = llm.format_search_results(results)
    except Exception as e:
        web_block = f"（联网检索失败：{e}）"

    if not hits and not (use_web and web_block):
        return "知识库里没有检索到相关内容。可以试着换个说法，或者打开「补充联网检索」。", ""

    try:
        reply = llm.chat(
            [{"role": "user", "content": prompts.qa_prompt(question, context, use_web, web_block)}],
            model=config.CHAT_MODEL,
            temperature=0.2,
        )
    except Exception as e:
        return f"调用模型失败：{e}", store_mod.format_sources(refs)

    return reply, store_mod.format_sources(refs)


# ---------------- 2. 资料整理 ----------------
def _material_for(topic, max_chars=6000):
    """取要整理的材料：按主题检索，或按文件名取整篇"""
    st = store_mod.store.stats()
    sources = list(st["sources"].keys())

    # 主题命中某个文件名 → 取该文件全部片段
    for src in sources:
        if topic and (topic in src or topic in os.path.basename(src)):
            texts = [r["text"] for r in store_mod.store.records if r["source"] == src]
            return "\n\n".join(texts)[:max_chars], f"整篇：{src}（{len(texts)} 段）"

    # 否则按语义检索
    hits = store_mod.store.search(topic or "主要内容", top_k=8, threshold=0.0)
    if not hits:
        return "", "没有找到可用于整理的内容"
    block, _ = store_mod.build_citation_block(hits)
    return block[:max_chars], f"检索到 {len(hits)} 段相关材料"


def organize(task, topic):
    if not store_mod.store.loaded():
        return "知识库还没建好，请先到「知识库」页重建索引。"

    material, note = _material_for(topic)
    if not material:
        return note

    try:
        reply = llm.chat(
            [{"role": "user", "content": prompts.organize_prompt(task, material)}],
            model=config.CHAT_MODEL,
            temperature=0.3,
        )
    except Exception as e:
        return f"调用模型失败：{e}"

    return f"{reply}\n\n---\n材料范围：{note}"


# ---------------- 3. 联网检索 ----------------
def search_web(query):
    query = (query or "").strip()
    if not query:
        return "请输入要检索的内容。", ""

    try:
        results = llm.web_search(query, count=6)
    except Exception as e:
        return f"联网检索失败：{e}", ""

    if not results:
        return "没有检索到结果。", ""

    table = llm.format_search_results(results)
    try:
        summary = llm.chat(
            [{"role": "user", "content": prompts.web_prompt(query, table)}],
            model=config.CHAT_MODEL,
            temperature=0.3,
        )
    except Exception as e:
        summary = f"（AI 总结失败：{e}）"

    return summary, table


# ---------------- 4. 英语学习 ----------------
def learn_english(text):
    text = (text or "").strip()
    if not text:
        return "输入一个单词、一个句子或一段话，我来讲解。"

    # 先看本地笔记里有没有相关记录，有就一起给模型参考
    context = ""
    if store_mod.store.loaded():
        hits = store_mod.store.search(text, top_k=2)
        if hits:
            context = "\n\n参考我的学习笔记：\n" + store_mod.build_citation_block(hits)[0]

    try:
        return llm.chat(
            [{"role": "user", "content": prompts.english_prompt(text) + context}],
            model=config.CHAT_MODEL,
            temperature=0.4,
        )
    except Exception as e:
        return f"调用模型失败：{e}"


# ---------------- 5. 知识库管理 ----------------
def kb_status():
    if not store_mod.store.loaded():
        return "尚未加载索引。", ""
    st = store_mod.store.stats()
    lines = [f"- {src}：{n} 段" for src, n in sorted(st["sources"].items(), key=lambda x: -x[1])]
    return f"共 {st['chunks']} 个片段，{len(st['sources'])} 个文件", "\n".join(lines)


def rebuild():
    msg = ensure_index(force=True)
    total, detail = kb_status()
    return msg, total, detail


# ---------------- 界面 ----------------
def build_ui():
    with gr.Blocks(title="RAG 个人学习助手") as demo:
        gr.Markdown("# 📚 RAG 个人学习助手")
        gr.Markdown(f"文档目录：`{config.DOCS_DIR}`　|　向量模型：{store_mod.emb.backend_name()}　|　对话模型：{config.CHAT_MODEL}")
        gr.Markdown(f"**{INIT_MSG}**")

        with gr.Tab("知识问答"):
            with gr.Row():
                with gr.Column(scale=3):
                    q = gr.Textbox(label="你的问题", lines=3, placeholder="比如：RAG 的完整流程是什么？")
                    use_web = gr.Checkbox(label="本地资料不够时，补充联网检索", value=False)
                    ask_btn = gr.Button("提问", variant="primary")
                    ans = gr.Markdown(label="回答")
                with gr.Column(scale=2):
                    srcs = gr.Textbox(label="引用来源", lines=16)

            ask_btn.click(answer_question, [q, use_web], [ans, srcs])
            q.submit(answer_question, [q, use_web], [ans, srcs])

        with gr.Tab("资料整理"):
            with gr.Row():
                with gr.Column(scale=1):
                    task = gr.Dropdown(
                        choices=list(prompts.ORGANIZE_TASKS.keys()),
                        value="摘要", label="整理方式",
                    )
                    topic = gr.Textbox(
                        label="整理哪部分", lines=2,
                        placeholder="留空=整库摘要；填文件名=整篇整理；填关键词=只整理相关片段",
                    )
                    go = gr.Button("开始整理", variant="primary")
                with gr.Column(scale=2):
                    out = gr.Markdown(label="整理结果")

            go.click(organize, [task, topic], [out])

        with gr.Tab("联网检索"):
            with gr.Row():
                with gr.Column():
                    wq = gr.Textbox(label="想查什么", lines=2, placeholder="比如：2026 年大学生 AI 竞赛有哪些")
                    wbtn = gr.Button("搜索并总结", variant="primary")
                    wsum = gr.Markdown(label="AI 总结")
                with gr.Column():
                    wraw = gr.Textbox(label="原始检索结果", lines=18)

            wbtn.click(search_web, [wq], [wsum, wraw])
            wq.submit(search_web, [wq], [wsum, wraw])

        with gr.Tab("英语学习"):
            with gr.Row():
                with gr.Column(scale=2):
                    etext = gr.Textbox(
                        label="要学的单词 / 句子 / 段落", lines=4,
                        placeholder="比如：If I were you, I would accept the offer.",
                    )
                    ebtn = gr.Button("讲解", variant="primary")
                with gr.Column(scale=3):
                    eout = gr.Markdown(label="讲解")

            ebtn.click(learn_english, [etext], [eout])
            etext.submit(learn_english, [etext], [eout])

        with gr.Tab("知识库"):
            gr.Markdown("把 PDF / Word / Markdown / TXT 放进 `docs` 目录，然后点「重建索引」。")
            bn = gr.Button("重建索引", variant="primary")
            total_box = gr.Textbox(label="总览", lines=2)
            detail_box = gr.Textbox(label="各文件片段数", lines=12)
            log_box = gr.Textbox(label="执行结果", lines=3)

            bn.click(rebuild, [], [log_box, total_box, detail_box])
            demo.load(kb_status, [], [total_box, detail_box])

        return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        inbrowser=False,
    )
