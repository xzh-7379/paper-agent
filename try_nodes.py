# 6.5 第 3 步的测试：花 3 次 embedding、2 次对话模型
import asyncio
from langchain.mcp import MCPAdapter
import library_client as client
import agent

results = []


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail)[:80])


async def main():
    # 1. 不用联网的两项
    fake = [{"paper": "ReAct", "page": 3, "score": 0.9, "text": "abc"}]
    text = agent.format_chunks(fake)
    check("format_chunks 拼得对", text == "[ReAct, 第3页]\nabc", repr(text))
    out = agent.grade_node({"question": "红烧肉怎么做", "query": "红烧肉怎么做", "retries": 0, "chunks": fake})
    check("距离 0.9 判成 far", out["grade"] == "far", out)

    transport = client.make_transport("backup_9papers")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)

        # 2. 对比题：每篇各检索 2 块，按距离从小到大排
        q = "ReAct 和 CRAG 有什么区别？"
        out = await agent.retrieve_node({"question": q, "query": q, "retries": 0, "papers": ["ReAct", "CRAG"]})
        names = [c["paper"] for c in out["chunks"]]
        scores = [round(c["score"], 3) for c in out["chunks"]]
        check("两篇各 2 块", names.count("ReAct") == 2 and names.count("CRAG") == 2, names)
        check("按距离从小到大", scores == sorted(scores), scores)

        # 3. 普通问题：检索 → 判断 → 回答
        q = "ReAct 是怎么把推理和行动结合起来的？"
        state = {"question": q, "query": q, "retries": 0}
        state.update(await agent.retrieve_node(state))
        check("全库检索 3 块", len(state["chunks"]) == 3, [c["paper"] for c in state["chunks"]])
        state.update(agent.grade_node(state))
        check("判断为 good", state["grade"] == "good", state["grade"])
        state.update(agent.answer_node(state))
        check("回答里有出处", "[ReAct, 第" in state["answer"], state["answer"].replace("\n", " "))

    print(f"★ 第 3 步：{sum(results)}/{len(results)}")


asyncio.run(main())