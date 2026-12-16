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

# 调一个工具，拿到返回的文字
async def call(client, name, args):
    result = await client.call_tool(name, args)
    return result.content[0].text

# 把 JSON 文字变回列表；不是 JSON 就打印出来，返回空列表
def to_list(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        print("  返回的不是 JSON：", text[:200])
        return []

async def test_list_papers(client):
    print("\n--- list_papers ---")
    text = await call(client, "list_papers", {})
    with open("papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)
    check("返回的 JSON 和 papers.json 一样", to_list(text) == papers)

async def test_search_papers(client):
    print("\n--- search_papers ---")
    # 1. 全库检索
    text = await call(client, "search_papers", {"query": "ReAct 是怎么把推理和行动结合起来的？"})
    chunks = to_list(text)
    for c in chunks:
        print("  ", c.get("score"), c.get("paper"), c.get("page"), repr(c.get("text", "")[:40]))
    check("默认返回 3 块", len(chunks) == 3)
    check("每块都有 paper、page、score、text 四个键",
          len(chunks) > 0 and all(set(c) == {"paper", "page", "score", "text"} for c in chunks))
    if len(chunks) > 0:
        check("第一名是 ReAct，距离小于 0.5", chunks[0].get("paper") == "ReAct" and chunks[0].get("score", 9) < 0.5)

    # 2. 只在一篇论文里检索
    text = await call(client, "search_papers", {"query": "检索评估器", "k": 2, "paper": "CRAG"})
    chunks = to_list(text)
    check("指定 CRAG、k=2：正好 2 块，全是 CRAG", [c.get("paper") for c in chunks] == ["CRAG", "CRAG"])

    # 3. 参数不对时，要返回「错误：」开头的文字
    bad_list = [
        ("检索内容是空的", {"query": "  "}),
        ("k 太大", {"query": "ReAct", "k": 100}),
        ("k 是 0", {"query": "ReAct", "k": 0}),
        ("库里没有的论文", {"query": "长期记忆", "paper": "MemGPT"}),
    ]
    for name, args in bad_list:
        text = await call(client, "search_papers", args)
        print("  ", text[:100])
        check(f"{name} → 返回「错误：」", text.startswith("错误："))

async def test_get_paper_text(client):
    print("\n--- get_paper_text ---")
    text = await call(client, "get_paper_text", {"paper": "ReAct"})
    print("  ", len(text), "个字，开头：", repr(text[:60]))
    check("ReAct 全文从 [第1页] 开始", text.startswith("[第1页]"))
    check("ReAct 最后一页 [第33页] 也在", "[第33页]" in text)

    bad_list = [
        ("库里没有的论文", "MemGPT"),
        ("空的论文名", ""),
        ("用 ../ 跑到 papers 文件夹外面", "../backup_9papers/papers/ReAct"),
    ]
    for name, paper in bad_list:
        text = await call(client, "get_paper_text", {"paper": paper})
        print("  ", repr(text[:80]))
        check(f"{name} → 返回「错误：」", text.startswith("错误："))

async def main():
    server = StdioServerParameters(command=sys.executable, args=["library_server.py"])
    async with Client(server) as client:
        result = await client.list_tools()
        print("服务器里的工具：", [tool.name for tool in result.tools])
        await test_list_papers(client)
        await test_search_papers(client)
        await test_get_paper_text(client)
    print(f"\n★ 通过 {passed}/{total}")

asyncio.run(main())