import asyncio
import sys
from mcp import Client, StdioServerParameters

# (说明, 传进去的编号, 返回的文字应该以什么开头)
cases = [
    ("随便的文字",             "abc",                   "错误：arXiv 编号格式不对"),
    ("空的",                   "  ",                    "错误：arXiv 编号格式不对"),
    ("编号后面夹带路径",       "2310.08560/../../x",    "错误：arXiv 编号格式不对"),
    ("已经在库里（ReAct）",    "2210.03629",            "错误：这篇已经在论文库里了"),
    ("已经在库里，带版本号",   "2210.03629v3",          "错误：这篇已经在论文库里了"),
    ("格式对但不存在",         "2310.99999",            "错误："),
    ("可以加的（MemGPT）",     "2310.08560",            "检查通过：MemGPT｜MemGPT: Towards"),
    ("可以加，带版本号和空格", " 2310.08560v2 ",        "检查通过：MemGPT｜MemGPT: Towards"),
    ("标题里没有冒号",         "1706.03762",            "检查通过：Attention-Is-All-You-Need｜"),
]

async def main():
    passed = 0
    server = StdioServerParameters(command=sys.executable, args=["library_server.py"])
    async with Client(server) as client:
        for name, arxiv_id, expect in cases:
            result = await client.call_tool("add_paper", {"arxiv_id": arxiv_id})
            text = result.content[0].text
            if text.startswith(expect):
                passed += 1
                print(f"✅ {name}：{text[:80]}")
            else:
                print(f"❌ {name}：{text[:200]}")
                print(f"   应该以「{expect}」开头")
    print(f"\n★ 通过 {passed}/{len(cases)}")

asyncio.run(main())