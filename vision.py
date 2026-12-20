"""用智谱视觉模型看图：传入图片路径，返回文字描述

用法：python vision.py <图片路径> [提问]
"""
import base64
import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
KEY = os.getenv("AI_API_KEY")
URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
MODELS = ["glm-4.6v", "glm-4v-plus", "glm-4v"]


def ask(image_path, question, model):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": b64}},
                    {"type": "text", "text": question},
                ],
            }
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    r = requests.post(URL, headers=headers, json=payload, timeout=120)
    return r


if __name__ == "__main__":
    img = sys.argv[1]
    q = sys.argv[2] if len(sys.argv) > 2 else "请详细描述这张图的内容，如果有文字请完整转录。"
    for m in MODELS:
        r = ask(img, q, m)
        print(f"--- 模型 {m}: HTTP {r.status_code} ---")
        if r.status_code == 200:
            print(r.json()["choices"][0]["message"]["content"])
            break
        print(r.text[:300])
