# 6.5 第 4 步的测试：不花 embedding，花 4 次对话模型
# 在 test_library 里做，不碰真正的论文库
import asyncio
import json
import os
import shutil
from langchain.mcp import MCPAdapter
import library_client as client
import agent

results = []


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail).replace("\n", " ")[:100])


# 从备份复制一份新的测试库
def copy_library():
    if os.path.exists("test_library"):
        shutil.rmtree("test_library")
    shutil.copytree("backup_9papers", "test_library")


# 服务端开着的时候，往清单里多写一篇，假装刚加了 MemGPT
def add_fake_paper():
    path = "test_library/papers.json"
    with open(path, "r", encoding="utf-8") as f:
        papers = json.load(f)
    papers.append({"short": "MemGPT", "title": "MemGPT: Towards LLMs as Operating Systems", "arxiv_id": "2310.08560"})
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(papers, ensure_ascii=False))


async def main():
    copy_library()
    check("不再 import knowledge", not hasattr(agent, "knowledge"), "")

    transport = client.make_transport("test_library")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)

        # 1. 论文清单
        names, text = await agent.get_paper_list()
        check("简称有 9 个", len(names) == 9, names)
        check("一行一篇，带标题", text.startswith("ReAct：ReAct: Synergizing") and len(text.split("\n")) == 9, text)

        # 2. 清单能刷新：加之前认不出，加之后认得出
        state = {"user_input": "MemGPT 是怎么管理长期记忆的？", "messages": [], "retries": 0}
        out = await agent.understand_node(state)
        check("加之前认不出 MemGPT", out["papers"] == [], out["papers"])
        add_fake_paper()
        out = await agent.understand_node(state)
        check("加之后认得出 MemGPT", out["papers"] == ["MemGPT"], out["papers"])

        # 3. 总结
        out = await agent.summarize_node({"papers": []})
        check("没认出论文时，列出最新的清单", "MemGPT" in out["answer"], out["answer"])
        out = await agent.summarize_node({"papers": ["ToT"]})
        ok = "【研究问题】" in out["answer"] and "【局限】" in out["answer"] and "[ToT, 第" in out["answer"]
        check("能总结 ToT", ok, out["answer"])

        # 4. 闲聊
        out = await agent.chat_node({"user_input": "你好"})
        check("闲聊正常", out["answer"] != "", out["answer"])

    print(f"★ 第 4 步：{sum(results)}/{len(results)}")


asyncio.run(main())