import requests
import os
import re
import math
from dotenv import load_dotenv

load_dotenv()

# 国产大模型API配置（兼容OpenAI格式，可替换为通义千问、DeepSeek等）
API_KEY = os.getenv("ZHIPU_API_KEY", "0f05e784c6ab4da597d7cb9a560bb0e1.lyW46nMiYaLH96Tu")
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
CHAT_MODEL = "glm-4-flash"
KNOWLEDGE_FILE = "src/knowledge.txt"
SIM_THRESHOLD = 0.15


# ========== 本地检索（不依赖在线 Embedding）==========
def tokenize(text):
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", text)
    if not text:
        return []
    if len(text) == 1:
        return [text]
    return [text[i:i + 2] for i in range(len(text) - 1)] + list(text)


def term_freq(tokens):
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    return tf


def cosine_sim(a, b):
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(min(a[k], b[k]) for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_knowledge_base(file_path):
    """读取本地txt，按行切成知识片段，并建好本地词频向量"""
    with open(file_path, "r", encoding="utf-8") as f:
        chunks = [line.strip() for line in f if line.strip()]
    chunk_tf = [term_freq(tokenize(c)) for c in chunks]
    return chunks, chunk_tf


def retrieve_relevant_chunks(query, chunks, chunk_tf, top_k=2):
    """本地相似度检索，返回最相关且超过阈值的片段"""
    q_tf = term_freq(tokenize(query))
    scored = [(cosine_sim(q_tf, c), i) for i, c in enumerate(chunk_tf)]
    scored.sort(reverse=True)
    return [chunks[i] for score, i in scored[:top_k] if score >= SIM_THRESHOLD]


def chat_with_ai(prompt):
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
        return f"调用出错：{str(e)}"


if __name__ == "__main__":
    print("=== RAG知识库问答系统（本地检索模式）===")
    print("正在加载知识库...")

    chunks, chunk_tf = load_knowledge_base(KNOWLEDGE_FILE)
    print(f"知识库加载完成，共 {len(chunks)} 条知识")
    print("输入 exit 退出程序\n")

    chat_history = []
    max_history = 5

    while True:
        query = input("请输入你的问题：")
        if query.lower() == "exit":
            break

        print("AI正在思考...")
        relevant_chunks = retrieve_relevant_chunks(query, chunks, chunk_tf)

        context = "\n".join(relevant_chunks) if relevant_chunks else "（未检索到相关资料）"
        history_str = "\n".join(chat_history)

        rag_prompt = f"""你是基于文档内容的智能问答助手。规则：
1. 只能依据下面【上下文】里的内容回答，禁止使用你自己的外部知识；
2. 上下文与问题无关时，必须回答“抱歉，知识库中没有找到相关内容”；
3. 回答要简短，直接给出结论。

对话历史：
{history_str}

上下文：
{context}

用户当前问题：{query}"""

        answer = chat_with_ai(rag_prompt)
        print(f"AI回复:{answer}\n")

        chat_history.append(f"用户：{query}")
        chat_history.append(f"AI:{answer}")
        if len(chat_history) > max_history * 2:
            chat_history = chat_history[2:]
