import asyncio
import json
import sys
from mcp import Client, StdioServerParameters

passed = 0
total = 0

def check(name, ok):
    global passed, total
    total += 1
    if ok:
        passed += 1
        print(f"✅ {name}")
    else:
        print(f"❌ {name}")

# 调 search_arxiv，拿到返回的文字
async def call(client, args):
    result = await client.call_tool("search_arxiv", args)
    return result.content[0].text

# 把 JSON 文字变回列表；不是 JSON 就打印出来，返回空列表
def to_list(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        print("  返回的不是 JSON：", text[:300])
        return []

async def main():
    server = StdioServerParameters(command=sys.executable, args=["library_server.py"])
    async with Client(server) as client:
        # 1. 搜一篇库里没有的
        print("\n--- 搜 MemGPT ---")
        papers = to_list(await call(client, {"query": "MemGPT"}))
        for p in papers:
            print("  ", p.get("arxiv_id"), p.get("year"), p.get("in_library"), p.get("title"))
        keys = {"arxiv_id", "title", "year", "summary", "in_library"}
        check("返回 1 到 5 篇", 1 <= len(papers) <= 5)
        check("每篇都有 5 个键", len(papers) > 0 and all(set(p) == keys for p in papers))
        ids = [p.get("arxiv_id") for p in papers]
        check("编号后面没有 v1、v2", len(ids) > 0 and all("v" not in i for i in ids))
        check("标题和摘要里没有换行", len(papers) > 0 and all("\n" not in p.get("title", "\n") + p.get("summary", "\n") for p in papers))
        check("摘要不超过 300 字", len(papers) > 0 and all(len(p.get("summary", "x" * 999)) <= 300 for p in papers))
        check("找到了 MemGPT（2310.08560），标着不在库里",
              any(p.get("arxiv_id") == "2310.08560" and p.get("in_library") is False for p in papers))

        # 2. 搜一篇库里已有的
        print("\n--- 搜 ReAct（库里已有）---")
        papers = to_list(await call(client, {"query": "ReAct Synergizing Reasoning and Acting in Language Models", "max_results": 3}))
        for p in papers:
            print("  ", p.get("arxiv_id"), p.get("year"), p.get("in_library"), p.get("title"))
        check("最多返回 3 篇", 1 <= len(papers) <= 3)
        check("找到了 ReAct（2210.03629），标着已在库里",
              any(p.get("arxiv_id") == "2210.03629" and p.get("in_library") is True for p in papers))

        # 3. 这几种都要返回「错误：」
        print("\n--- 出错的情况 ---")
        bad_list = [
            ("搜索内容是空的", {"query": " "}),
            ("max_results 太大", {"query": "agent", "max_results": 50}),
            ("max_results 是 0", {"query": "agent", "max_results": 0}),
            ("什么都搜不到", {"query": "zzqxjkvwpq"}),
        ]
        for name, args in bad_list:
            text = await call(client, args)
            print("  ", text[:100])
            check(f"{name} → 返回「错误：」", text.startswith("错误："))

    print(f"\n★ 通过 {passed}/{total}")

asyncio.run(main())