import gradio as gr
import requests
import numpy as np
import faiss
import os
from dotenv import load_dotenv

# ========== 配置项（和 main.py 完全一致）==========
# 只从项目根目录的 .env / 环境变量读取密钥，源码中不再保存任何密钥
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

API_KEY = os.getenv("AI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "未检测到 AI_API_KEY。请在项目根目录创建 .env 文件并写入 "
        "AI_API_KEY=你的密钥（可参考 .env.example），或通过环境变量注入。"
    )
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
EMBEDDING_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
EMBEDDING_MODEL = "embedding-3"
CHAT_MODEL = "glm-4-flash"
KNOWLEDGE_FILE = "./src/knowledge.txt"
VECTOR_INDEX_PATH = "./vector_store/faiss.index"

# ========== 工具函数 ==========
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
            # 把接口返回的错误码带出来（如 1113 表示账户资源不足），避免只看到 429 而不知原因
            raise RuntimeError(f"HTTP {response.status_code} {response.text[:300]}")
        result = response.json()
        return result["data"][0]["embedding"]
    except Exception as e:
        print(f"向量生成失败: {e}")
        return None

def split_text(text, chunk_size=500, chunk_overlap=100):
    """纯Python递归字符切分,优先按段落、句子、词语切分，保证语义完整"""
    separators = ["\n\n", "\n", "。", "!", "?", " ", ""]

    def _split_recursive(text, sep_index):
        # 所有分隔符都用完了，直接按字符硬切
        if sep_index >= len(separators):
            chunks = []
            step = chunk_size - chunk_overlap
            for i in range(0, len(text), step):
                chunk = text[i:i+chunk_size].strip()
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
            # 拼接当前块
            if current_chunk:
                candidate = current_chunk + sep + part
            else:
                candidate = part

            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                # 当前块满了，先存上
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                # 单段就超块大小，往下一级更细的分隔符切
                if len(part) > chunk_size:
                    sub_chunks = _split_recursive(part, sep_index + 1)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    # 保留重叠部分，开始新块
                    overlap_start = max(0, len(current_chunk) - chunk_overlap)
                    current_chunk = current_chunk[overlap_start:] + sep + part

        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        return chunks

    return _split_recursive(text, 0)


def build_vector_db():
    """加载知识库并构建向量库"""
    # 读取文档
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    
    # 切分文本
    chunks = split_text(text)
    
    # 生成所有片段的向量
    vectors = []
    valid_chunks = []
    for chunk in chunks:
        vec = get_embedding(chunk)
        if vec:
            vectors.append(vec)
            valid_chunks.append(chunk)
    
    # 构建 FAISS 索引
    if not vectors:
        raise RuntimeError(
            f"向量库构建失败：{len(chunks)} 个文本片段全部向量化失败，未得到任何向量。"
            "请检查 AI_API_KEY 的 embedding 额度"
            "（智谱错误码 1113 表示账户资源不足）或网络连接。"
        )
    vector_array = np.array(vectors).astype("float32")
    dimension = vector_array.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vector_array)
    
    # 保存索引
    os.makedirs(os.path.dirname(VECTOR_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, VECTOR_INDEX_PATH)
    
    # 保存文本片段
    with open("./vector_store/chunks.txt", "w", encoding="utf-8") as f:
        f.write("\n=====CHUNK=====\n".join(valid_chunks))
    
    return index, valid_chunks, f"知识库构建完成，共 {len(valid_chunks)} 个文本片段"

def load_vector_db():
    """加载本地向量库"""
    index = faiss.read_index(VECTOR_INDEX_PATH)
    with open("./vector_store/chunks.txt", "r", encoding="utf-8") as f:
        chunks = f.read().split("\n=====CHUNK=====\n")
    return index, chunks

def search_similar(index, chunks, query, top_k=3, threshold=0.8):
    """检索最相似且高于相似度阈值的文本片段"""
    query_vec = get_embedding(query)
    if not query_vec:
        return []

    query_array = np.array([query_vec]).astype("float32")
    distances, indices = index.search(query_array, top_k)
    
    # FAISS的L2距离转余弦相似度
    similarities = 1 - distances[0] / 2
    
    results = []
    for idx, sim in zip(indices[0], similarities):
        if idx < len(chunks) and sim >= threshold:
            results.append(chunks[idx])
    return results


def chat_with_llm(prompt):
    """调用大模型生成回答"""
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
        response = requests.post(BASE_URL, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except Exception as e:
        return f"调用大模型失败: {e}"

# ========== RAG 问答核心 ==========
def rag_answer(question):
    """完整 RAG 问答流程"""
    # 检索相关片段
    related_docs = search_similar(index, chunks, question)
    
    # 拼接提示词
    context = "\n\n".join(related_docs)
    prompt = f"""你是一个严格基于知识库的问答助手，必须完全依据下方的参考资料回答用户问题。
规则：
1. 答案只能从参考资料中提取，绝对不允许使用你自身的知识进行补充、编造或推理。
2. 如果参考资料为空，或者没有与问题相关的内容，直接回复“抱歉，知识库中没有找到相关内容。”
3. 回答要简洁准确，不要重复资料里的无关信息。

参考资料：
{context}

用户问题：{question}
回答："""

    
    # 生成回答
    answer = chat_with_llm(prompt)
    
    # 格式化原文片段
    source_text = ""
    for i, doc in enumerate(related_docs):
        source_text += f"片段 {i+1}：\n{doc}\n\n"
    
    return answer, source_text.strip()

# ========== 初始化向量库 ==========
if os.path.exists(VECTOR_INDEX_PATH):
    index, chunks = load_vector_db()
    init_msg = "已加载本地向量库"
else:
    index, chunks, init_msg = build_vector_db()

# ========== Gradio 网页界面 ==========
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
