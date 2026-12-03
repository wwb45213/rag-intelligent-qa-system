import requests
import os
import numpy as np
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 只从项目根目录的 .env / 环境变量读取密钥，源码中不再保存任何密钥
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# 国产大模型API配置（兼容OpenAI格式，可替换为通义千问、智谱、DeepSeek等）
API_KEY = os.getenv("AI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "未检测到 AI_API_KEY。请在项目根目录创建 .env 文件并写入 "
        "AI_API_KEY=你的密钥（可参考 .env.example），或通过环境变量注入。"
    )
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
# 嵌入模型接口（用于文本向量化）
EMBEDDING_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
EMBEDDING_MODEL = "embedding-3"
def get_embedding(text):
    """调用智谱接口把文本转成向量"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    data = {
        "model": EMBEDDING_MODEL,
        "input": text
    }
    try:
        response = requests.post(EMBEDDING_URL, headers=headers, json=data, timeout=30)
        if response.status_code != 200:
            # 把接口返回的错误码带出来（如 1113 表示账户资源不足），便于定位
            raise RuntimeError(f"HTTP {response.status_code} {response.text[:300]}")
        result = response.json()
        return result["data"][0]["embedding"]
    except Exception as e:
        print(f"向量化出错：{str(e)}")
        return None
def load_knowledge_base(file_path):
    """读取本地txt文档,用递归字符切分器切成知识块，并全部转成向量保存"""
    with open(file_path, "r", encoding="utf-8") as f:
        full_text = f.read()

    # 递归字符切分：优先按段落、句子、词语切分，保证语义完整
    separators = ["\n\n", "\n", "。", "!", "?", " ", ""]

    def _split_recursive(text, sep_index):
        if sep_index >= len(separators):
            chunks = []
            step = 500 - 100
            for i in range(0, len(text), step):
                chunk = text[i:i+500].strip()
                if chunk:
                    chunks.append(chunk)
            return chunks

        sep = separators[sep_index]
        parts = text.split(sep)
        chunks = []
        current_chunk = ""

        for part in parts:
            if not part.strip():
                continue
            if current_chunk:
                candidate = current_chunk + sep + part
            else:
                candidate = part

            if len(candidate) <= 500:
                current_chunk = candidate
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                if len(part) > 500:
                    sub_chunks = _split_recursive(part, sep_index + 1)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    overlap_start = max(0, len(current_chunk) - 100)
                    current_chunk = current_chunk[overlap_start:] + sep + part

        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        return chunks

    chunks = _split_recursive(full_text, 0)

    embeddings = []
    # 只保留成功向量化的片段，保证 chunks 与 embeddings 一一对应
    valid_chunks = []
    for chunk in chunks:
        vec = get_embedding(chunk)
        if vec:
            embeddings.append(vec)
            valid_chunks.append(chunk)

    if not embeddings:
        raise RuntimeError(
            f"知识库加载失败：{len(chunks)} 个文本片段全部向量化失败，未得到任何向量。"
            "请检查 AI_API_KEY 的 embedding 额度"
            "（智谱错误码 1113 表示账户资源不足）或网络连接。"
        )
    return valid_chunks, np.array(embeddings)

def retrieve_relevant_chunks(query, chunks, embeddings, top_k=3, threshold=0.8):
    """计算问题与知识库的语义相似度，返回最相关且高于阈值的片段"""
    query_vec = get_embedding(query)
    if not query_vec:
        return []

    # 计算余弦相似度
    query_vec = np.array(query_vec)
    similarities = np.dot(embeddings, query_vec) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec))

    # 只保留高于阈值的片段
    valid_indices = np.where(similarities >= threshold)[0]
    if len(valid_indices) == 0:
        return []
    
    # 从符合条件的里面取相似度最高的top_k条
    top_indices = valid_indices[np.argsort(similarities[valid_indices])[-top_k:][::-1]]
    return [chunks[i] for i in top_indices]


def chat_with_ai(prompt):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    data = {
        "model": "glm-4-flash",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }

    try:
        response = requests.post(BASE_URL, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except Exception as e:
        return f"调用出错：{str(e)}"

if __name__ == "__main__":
    print("=== RAG知识库问答系统 ===")
    print("正在加载知识库并生成向量...")
    
    # 加载本地知识库并向量化
    chunks, embeddings = load_knowledge_base("src/knowledge.txt")
    print(f"知识库加载完成，共 {len(chunks)} 条知识")
    print("输入 exit 退出程序\n")

    # 对话历史记录
    chat_history = []
    # 最多保留最近5轮对话
    max_history = 5

    while True:
        query = input("请输入你的问题：")
        if query.lower() == "exit":
            break

        print("AI正在思考...")
        # 第一步：从知识库检索相关片段
        relevant_chunks = retrieve_relevant_chunks(query, chunks, embeddings)

        # 第二步：拼接对话历史 + 检索资料 + 当前问题
        context = "\n".join(relevant_chunks)
        history_str = "\n".join(chat_history)

        rag_prompt = f"""你是一个严格基于知识库的问答助手，必须完全依据下方的参考资料回答用户问题。
规则：
1. 答案只能从参考资料中提取，绝对不允许使用你自身的知识进行补充、编造或推理。
2. 如果参考资料为空，或者没有与问题相关的内容，直接回复“抱歉，知识库中没有找到相关内容。”
3. 回答要简洁准确，不要重复资料里的无关信息。

参考资料：
{context}

用户当前问题：{query}"""


        # 第三步：调用大模型生成答案
        answer = chat_with_ai(rag_prompt)
        print(f"AI回复:{answer}\n")

        # 把本轮对话加入历史记录
        chat_history.append(f"用户：{query}")
        chat_history.append(f"AI:{answer}")

        # 超过最大轮数就删掉最早的对话
        if len(chat_history) > max_history * 2:
            chat_history = chat_history[2:]
