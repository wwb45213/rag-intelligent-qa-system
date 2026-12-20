"""
本地向量化模块（不联网、不消耗任何 API 额度）

用 fastembed + BAAI/bge-small-zh-v1.5（ONNX 版，约 100MB，CPU 几十毫秒一条）。
首次运行会从 hf-mirror 下载模型，之后完全离线。

为什么不直接用智谱 embedding：
  智谱的 embedding-3 是按 tokens 计费的，账户额度用完后会返回 429 / code 1113。
  本地模型没有额度限制，适合教学项目和离线演示。
"""
import os

# 国内访问 huggingface.co 不稳定，默认走镜像；想换回官方可自行设置环境变量
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np

MODEL_NAME = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

_model = None
_failed = False


def _get_model():
    """惰性加载，避免 import 时就下载模型"""
    global _model, _failed
    if _model is not None:
        return _model
    if _failed:
        return None
    try:
        from fastembed import TextEmbedding

        print(f"[本地向量] 正在加载 {MODEL_NAME}（首次会下载，之后秒开）...")
        _model = TextEmbedding(model_name=MODEL_NAME)
        print("[本地向量] 模型就绪")
        return _model
    except Exception as e:
        print(f"[本地向量] 加载失败：{e}")
        _failed = True
        return None


def embed(texts):
    """批量向量化，返回 float32 的二维数组（已做 L2 归一化）"""
    model = _get_model()
    if model is None:
        return None

    if isinstance(texts, str):
        texts = [texts]

    vectors = np.array(list(model.embed(texts)), dtype="float32")
    # 归一化后，FAISS 的 L2 距离可以直接换算成余弦相似度
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def get_local_embedding(text):
    """单条文本向量化；失败返回 None（和原来的接口签名保持一致）"""
    vecs = embed([text])
    if vecs is None or len(vecs) == 0:
        return None
    return vecs[0].tolist()


if __name__ == "__main__":
    v = get_local_embedding("测试一下本地向量")
    print("维度:", len(v) if v else None)
