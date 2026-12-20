"""向量化统一入口：本地模型（默认）或智谱在线接口

对外只暴露 embed(texts) -> np.ndarray(已 L2 归一化)
"""
import numpy as np
import requests

import config


def _api_embed(texts):
    """智谱 embedding-3，按 tokens 计费"""
    key = config.require_key()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    vectors = []
    # 接口一次可传多条；分批避免单次过大
    for i in range(0, len(texts), 16):
        batch = texts[i:i + 16]
        r = requests.post(
            config.EMBEDDING_URL,
            headers=headers,
            json={"model": config.EMBEDDING_MODEL, "input": batch},
            timeout=60,
        )
        if r.status_code != 200:
            raise RuntimeError(
                f"向量化失败 HTTP {r.status_code} {r.text[:200]}"
                "（若是 429/1113，说明 embedding 额度不足，请把 EMBEDDING_BACKEND 设为 local）"
            )
        data = r.json()["data"]
        # 接口可能不保证顺序，按 index 排序
        data.sort(key=lambda d: d.get("index", 0))
        vectors.extend([d["embedding"] for d in data])

    arr = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _local_embed(texts):
    """本地 fastembed + bge-small-zh，免费离线"""
    from local_embedding import embed as local_embed

    vecs = local_embed(texts)
    if vecs is None:
        raise RuntimeError("本地向量模型加载失败，请检查 fastembed 是否安装、模型是否已下载")
    arr = np.asarray(vecs, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def embed(texts):
    """批量向量化，返回 (N, D) 的 float32 数组，已归一化"""
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.zeros((0, 512), dtype="float32")

    if config.EMBEDDING_BACKEND == "api":
        return _api_embed(texts)
    return _local_embed(texts)


def embed_one(text):
    return embed([text])[0]


def backend_name():
    return "智谱 embedding-3（在线）" if config.EMBEDDING_BACKEND == "api" else "本地 bge-small-zh-v1.5"