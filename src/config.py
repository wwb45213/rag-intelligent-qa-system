"""集中配置：所有可调参数都在这里，或从 .env 读取"""
import os

from dotenv import load_dotenv

# 项目根目录（src 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# ---------- 接口 ----------
API_KEY = os.getenv("AI_API_KEY")
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
EMBEDDING_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
WEB_SEARCH_URL = "https://open.bigmodel.cn/api/paas/v4/web_search"

# ---------- 模型 ----------
CHAT_MODEL = os.getenv("CHAT_MODEL", "glm-4-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embedding-3")
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()

# ---------- 路径 ----------
DOCS_DIR = os.getenv("DOCS_DIR") or os.path.join(BASE_DIR, "docs")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")
INDEX_PATH = os.path.join(VECTOR_DIR, "faiss.index")
META_PATH = os.path.join(VECTOR_DIR, "meta.json")

# ---------- 检索 ----------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "4"))
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.48"))

# ---------- 联网检索 ----------
SEARCH_ENGINE = os.getenv("SEARCH_ENGINE", "search_std")  # search_std / search_pro


def require_key():
    """需要联网调用时再检查密钥，读文档/建库不依赖它"""
    if not API_KEY:
        raise RuntimeError(
            "未检测到 AI_API_KEY。请在项目根目录的 .env 中写入 AI_API_KEY=你的密钥"
            "（可参考 .env.example），或通过环境变量注入。"
        )
    return API_KEY