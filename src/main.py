"""命令行版问答（不启动网页）"""
import sys

import config
import llm
import prompts
import store as store_mod


def main():
    print("=== RAG 个人学习助手（命令行版）===")
    print(f"文档目录：{config.DOCS_DIR}")
    print(store_mod.build_index() if not store_mod.store.load() else store_mod.store.stats())
    print("\n输入问题即可提问，输入 exit 退出。\n")

    while True:
        try:
            q = input("你问：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() == "exit":
            break

        hits = store_mod.store.search(q)
        if not hits:
            print("助手：资料里没有找到相关内容。\n")
            continue

        context, refs = store_mod.build_citation_block(hits)
        answer = llm.chat(
            [{"role": "user", "content": prompts.qa_prompt(q, context)}],
            temperature=0.2,
        )
        print(f"\n助手：{answer}\n")
        print("来源：")
        for r in refs:
            loc = r["source"] + (f" 第{r['page']}页" if r["page"] else "")
            print(f"  [{r['index']}] {loc}（{r['score']}）")
        print()


if __name__ == "__main__":
    sys.exit(main())