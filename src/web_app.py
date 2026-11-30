import gradio as gr
import requests
import os
import re
import math
from dotenv import load_dotenv

# 读取项目根目录 .env 中的 ZHIPU_API_KEY
load_dotenv()

# ========== 配置项 ==========
API_KEY = os.getenv("ZHIPU_API_KEY", "0f05e784c6ab4da597d7cb9a560bb0e1.lyW46nMiYaLH96Tu")
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
CHAT_MODEL = "glm-4-flash"
KNOWLEDGE_FILE = "./src/knowledge.txt"


# ========== 本地检索（不依赖在线 Embedding，避免额度/限流问题）==========
def tokenize(text):
    """把文本切成中文/英文/数字的二元字组 + 单字，用于本地相似度匹配"""
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", text)
    if not text:
        return []
    if len(text) == 1:
        return [text]
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    return bigrams + list(text)


def term_freq(tokens):
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    return tf


def cosine_sim(a, b):
    """两个词频向量的余弦相似度"""
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(min(a[k], b[k]) for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_chunks():
    """按行读取知识库，非空行作为一个知识片段"""
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


# 启动时一次性把知识库读入并建好本地词频向量
chunks = load_chunks()
chunk_tf = [term_freq(tokenize(c)) for c in chunks]


SIM_THRESHOLD = 0.15  # 相似度低于该值视为不相关，过滤掉弱匹配


def search_similar(question, top_k=3):
    """本地检索：返回与问题最相似、且超过阈值的 top_k 个片段"""
    q_tf = term_freq(tokenize(question))
    scored = [(cosine_sim(q_tf, c), i) for i, c in enumerate(chunk_tf)]
    scored.sort(reverse=True)
    results = [chunks[i] for score, i in scored[:top_k] if score >= SIM_THRESHOLD]
    return results


# ========== 大模型回答（走智谱对话接口）==========
def chat_with_llm(prompt):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    data = {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2
    }
    try:
        response = requests.post(BASE_URL, headers=headers, json=data, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except Exception as e:
        return f"调用大模型失败: {e}"


# ========== RAG 问答核心 ==========
def rag_answer(question):
    # 1. 本地检索相关片段
    related_docs = search_similar(question)

    # 2. 拼接提示词
    context = "\n\n".join(related_docs) if related_docs else "（未检索到相关资料）"
    prompt = f"""你是基于文档内容的智能问答助手。规则：
1. 只能依据下面【上下文】里的内容回答，禁止使用你自己的外部知识；
2. 上下文与问题无关时，必须回答“抱歉，知识库中没有找到相关内容”；
3. 回答要简短，直接给出结论。

上下文：
{context}

用户问题：{question}

回答："""

    # 3. 生成回答
    answer = chat_with_llm(prompt)

    # 4. 格式化原文片段
    source_text = ""
    for i, doc in enumerate(related_docs):
        source_text += f"片段 {i + 1}：\n{doc}\n\n"

    return answer, source_text.strip()


# ========== Gradio 网页界面 ==========
init_msg = f"已加载本地知识库，共 {len(chunks)} 个文本片段（本地检索模式）"

with gr.Blocks(title="RAG 智能问答系统") as demo:
    gr.Markdown("# 🤖 RAG 智能问答系统")
    gr.Markdown("基于检索增强生成技术，结合本地知识库实现精准问答")
    gr.Markdown(f"✅ {init_msg}")

    with gr.Row():
        with gr.Column(scale=2):
            question_input = gr.Textbox(label="请输入你的问题", placeholder="在这里输入问题...", lines=2)
            submit_btn = gr.Button("提交问题", variant="primary")

            answer_output = gr.Textbox(label="AI 回答", lines=8)

        with gr.Column(scale=1):
            source_output = gr.Textbox(label="检索到的原文片段", lines=12)

    submit_btn.click(
        fn=rag_answer,
        inputs=question_input,
        outputs=[answer_output, source_output]
    )

if __name__ == "__main__":
    demo.launch(share=False)
