# 6.5 第 1 步的测试：不用对话模型，不花 embedding
import asyncio
import json
from langchain.mcp import MCPAdapter
import library_client as client

results = []


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail)[:80])


async def main():
    transport = client.make_transport("backup_9papers")
    async with MCPAdapter(transport) as adapter:   # 已经连上服务器的客户端
        await client.load_tools(adapter)
        check("拿到 6 个工具", len(client.TOOLS_BY_NAME) == 6, list(client.TOOLS_BY_NAME))

        text = await client.call_tool("list_papers", {})
        check("返回的是字符串", type(text) is str, type(text))
        check("备份库里是 9 篇", type(text) is str and text.startswith("[") and len(json.loads(text)) == 9, text)

        text = await client.call_tool("search_papers", {"query": "ReAct", "k": 99})
        check("k 超出范围", str(text).startswith("错误：k 要在"), text)

        text = await client.call_tool("get_paper_text", {"paper": "../../evil"})
        check("论文名填 ../../evil", str(text).startswith("错误：论文库里没有"), text)

        text = await client.call_tool("abc", {})
        check("工具名不存在", str(text).startswith("错误：没有 abc"), text)

    print(f"★ 第 1 步：{sum(results)}/{len(results)}")


asyncio.run(main())
