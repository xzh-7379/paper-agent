# 6.6 第 2 步的测试：在整个图里走一遍 manage 循环。花约 15 次对话模型、1 次 embedding，会真的搜 arXiv
# 在 test_library 里做，不碰真正的论文库
import asyncio
import os
import shutil
from langchain.mcp import MCPAdapter
import library_client as client
import agent

results = []


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail).replace("\n", " ")[:200])


# 从备份复制一份新的测试库
def copy_library():
    if os.path.exists("test_library"):
        shutil.rmtree("test_library")
    shutil.copytree("backup_9papers", "test_library")


# 聊一句。steps 平时是 0，测上限时才改
async def chat(user_input, thread_id, steps=0):
    print(f"\n你：{user_input}")
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"user_input": user_input, "retries": 0, "work_messages": [], "steps": steps}
    return await agent.graph.ainvoke(inputs, config)


async def main():
    copy_library()
    transport = client.make_transport("test_library")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)

        # 1. 搜 arXiv：模型 → 工具 → 模型 → 回答
        out = await chat("帮我去 arXiv 搜一下 MemGPT", "a")
        types = [m.type for m in out["work_messages"]]
        check("走了循环", types[:2] == ["ai", "tool"] and types[-1] == "ai", types)
        check("回答里有编号", "2310.08560" in out["answer"], out["answer"])
        check("记忆里只有 2 条", len(out["messages"]) == 2, [m.type for m in out["messages"]])

        # 2. 看清单：工作记录要从头开始，不能带着上一轮的
        out = await chat("库里现在有哪些论文？", "a")
        tools = [m.name for m in out["work_messages"] if m.type == "tool"]
        check("工作记录没有带上一轮的", tools == ["list_papers"], tools)
        check("回答里列出了论文", "Reflexion" in out["answer"], out["answer"])

        # 3. 先问一个问题，再把回答存成笔记
        out = await chat("ReAct 是怎么把推理和行动结合起来的？", "a")
        out = await chat("把刚才的回答存成笔记", "a")
        tools = [m.name for m in out["work_messages"] if m.type == "tool"]
        path = "test_library/notes/ReAct.md"
        text = ""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        check("笔记存到了 ReAct.md，保留出处", "[ReAct, 第" in text, f"调了 {tools}，笔记：{text}")
        check("告诉用户存好了", "存" in out["answer"], out["answer"])

        # 4. 步数到上限：直接从最后一次开始，调完工具就该停
        out = await chat("库里现在有哪些论文？", "b", agent.MAX_STEPS - 1)
        check("到上限会停下来", "还没做完" in out["answer"], out["answer"])

    print(f"\n★ 6.6 第 2 步：{sum(results)}/{len(results)}")


asyncio.run(main())