# 6.5 第 2 步的测试：不用对话模型，花 2 次 embedding
import asyncio
from langchain.mcp import MCPAdapter
import library_client as client

results = []


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail)[:80])


async def main():
    transport = client.make_transport("backup_9papers")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)

        # 1. 全库检索
        chunks = await client.search("ReAct 是怎么把推理和行动结合起来的？")
        check("默认返回 3 块", type(chunks) is list and len(chunks) == 3, type(chunks))
        first = chunks[0]
        check("每块有 4 样东西", sorted(first) == ["page", "paper", "score", "text"], list(first))
        check("第一名是 ReAct", first["paper"] == "ReAct", f"{first['paper']} 第{first['page']}页 距离 {first['score']:.3f}")

        # 2. 只在一篇里检索
        chunks = await client.search("检索评估器是做什么的？", 2, "CRAG")
        names = [c["paper"] for c in chunks]
        check("只在 CRAG 里检索 2 块", names == ["CRAG", "CRAG"], names)

        # 3. 论文清单、全文
        papers = await client.list_papers()
        check("清单是 9 篇的列表", type(papers) is list and len(papers) == 9, type(papers))
        text = await client.get_full_text("CoT")
        check("全文从第 1 页开始", text.startswith("[第1页]"), repr(text[:30]))

        # 4. 工具返回「错误：」时，要抛异常
        try:
            result = await client.search("ReAct", 99)
            check("k 太大会抛异常", False, f"没有抛异常，返回了 {result}")
        except Exception as e:
            check("k 太大会抛异常", "k 要在" in str(e), e)

        try:
            result = await client.get_full_text("MemGPT")
            check("库里没有的论文会抛异常", False, f"没有抛异常，返回了 {result}")
        except Exception as e:
            check("库里没有的论文会抛异常", "论文库里没有" in str(e), e)

    print(f"★ 第 2 步：{sum(results)}/{len(results)}")


asyncio.run(main())