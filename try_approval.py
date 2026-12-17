# 6.7 的测试：加论文前会不会停下来问。花约 12 次对话模型、57 次 embedding，要两分钟左右
# 在 test_library 里做，不碰真正的论文库
import asyncio
import json
import os
import shutil
from langchain.mcp import MCPAdapter
from langgraph.types import Command
import library_client as client
import agent

results = []


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail).replace("\n", " ")[:200])


def copy_library():
    if os.path.exists("test_library"):
        shutil.rmtree("test_library")
    shutil.copytree("backup_9papers", "test_library")


# 测试库的清单里现在有几篇
def count_papers():
    with open("test_library/papers.json", "r", encoding="utf-8") as f:
        return len(json.load(f))


def make_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


async def chat(user_input, thread_id):
    print(f"\n你：{user_input}")
    inputs = {"user_input": user_input, "retries": 0, "work_messages": [], "steps": 0}
    return await agent.graph.ainvoke(inputs, make_config(thread_id))


# 代替用户回答确认
async def reply(text, thread_id):
    print(f"确认时输入：{text}")
    return await agent.graph.ainvoke(Command(resume=text), make_config(thread_id))


async def main():
    copy_library()
    transport = client.make_transport("test_library")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)

        # 1. 搜论文不用确认
        out = await chat("帮我去 arXiv 搜一下 MemGPT", "a")
        check("搜论文不会停下来问", "__interrupt__" not in out, out.get("answer", ""))

        # 2. 加论文要停下来，拒绝就不加
        out = await chat("把 arXiv 上的 2310.08560 这篇加进论文库", "b")
        stopped = "__interrupt__" in out
        question = out["__interrupt__"][0].value if stopped else "没有停下来"
        check("加论文会停下来问", stopped and "2310.08560" in question, question)
        check("停下来时还没有加", count_papers() == 9, f"{count_papers()} 篇")
        if stopped:
            out = await reply("n", "b")
        check("拒绝后没有加", count_papers() == 9 and "__interrupt__" not in out, f"{count_papers()} 篇，{out.get('answer', '')}")

        # 3. 同意才加，而且只加一次
        out = await chat("把 arXiv 上的 2310.08560 这篇加进论文库", "c")
        if "__interrupt__" in out:
            print("（正在下载、算向量，要一两分钟）")
            out = await reply("y", "c")
        tools = [m.name for m in out["work_messages"] if m.type == "tool"]
        check("同意后加进去了", count_papers() == 10, f"{count_papers()} 篇，{out.get('answer', '')}")
        check("add_paper 只执行了一次", tools == ["add_paper"], tools)

        # 4. 加完马上能检索到
        out = await chat("MemGPT 是怎么管理长期记忆的？", "c")
        names = [c["paper"] for c in out.get("chunks", [])]
        check("加完马上能问", "MemGPT" in names and out["grade"] == "good", f"{names} {out['answer']}")

    print(f"\n★ 6.7：{sum(results)}/{len(results)}")


asyncio.run(main())