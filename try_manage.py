# 6.6 第 1 步的测试：只看模型选哪个工具，不真的执行。花 5 次对话模型，不花 embedding
import asyncio
import json
from langchain.mcp import MCPAdapter
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import library_client as client
import agent

results = []

SEARCH_RESULT = json.dumps([
    {"arxiv_id": "2310.08560", "title": "MemGPT: Towards LLMs as Operating Systems", "year": 2023,
     "summary": "Large language models are constrained by limited context windows.", "in_library": False},
    {"arxiv_id": "2304.03442", "title": "Generative Agents: Interactive Simulacra of Human Behavior", "year": 2023,
     "summary": "Believable proxies of human behavior.", "in_library": True},
], ensure_ascii=False)


def check(name, ok, detail):
    results.append(ok)
    print("✅" if ok else "❌", name, "→", str(detail).replace("\n", " ")[:200])


def make_state(user_input, question, messages):
    return {"user_input": user_input, "question": question, "messages": messages,
            "retries": 0, "work_messages": [], "steps": 0}


# 模型选了哪个工具、填了什么参数；没选工具就返回空
def first_call(out):
    calls = out["work_messages"][-1].tool_calls
    if len(calls) == 0:
        return "", {}
    return calls[0]["name"], calls[0]["args"]


async def main():
    transport = client.make_transport("backup_9papers")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)

        # 1. 搜 arXiv
        state = make_state("帮我去 arXiv 搜一下 MemGPT", "帮我去 arXiv 搜一下 MemGPT", [])
        out = await agent.manage_node(state)
        name, args = first_call(out)
        check("搜论文 → search_arxiv", name == "search_arxiv" and "memgpt" in str(args).lower(), f"{name} {args}")
        check("步数加 1，还没有回答", out["steps"] == 1 and "answer" not in out, f"steps={out['steps']}")

        # 2. 把工具结果交回去，模型应该直接回答，而且写出编号
        call_id = out["work_messages"][-1].tool_calls[0]["id"] if name else "x"
        tool_message = ToolMessage(content=SEARCH_RESULT, tool_call_id=call_id, name="search_arxiv")
        state.update(out)
        state["work_messages"] = state["work_messages"] + [tool_message]
        out = await agent.manage_node(state)
        answer = out.get("answer", "")
        check("看到结果后直接回答，写出编号", "2310.08560" in answer, answer)
        check("工作记录有 3 条", len(out["work_messages"]) == 3, [m.type for m in out["work_messages"]])

        # 3. 看清单
        out = await agent.manage_node(make_state("库里现在有哪些论文？", "库里现在有哪些论文？", []))
        name, args = first_call(out)
        check("看清单 → list_papers", name == "list_papers", f"{name} {args}")

        # 4. 「第 1 篇」要从历史里找到编号
        history = [HumanMessage(content="帮我去 arXiv 搜一下 MemGPT"),
                   AIMessage(content="找到这些论文：\n1. MemGPT: Towards LLMs as Operating Systems，2023 (arXiv: 2310.08560)\n"
                                     "2. Generative Agents，2023 (arXiv: 2304.03442)，已在库里\n要把哪一篇加进库？")]
        out = await agent.manage_node(make_state("把第 1 篇加进库里", "把第 1 篇 MemGPT 加进库里", history))
        name, args = first_call(out)
        check("加第 1 篇 → add_paper，编号对", name == "add_paper" and "2310.08560" in str(args), f"{name} {args}")

        # 5. 存笔记，出处要保留
        history = [HumanMessage(content="ReAct 是怎么结合推理和行动的？"),
                   AIMessage(content="ReAct 让模型交替生成推理和行动，用推理决定下一步做什么 [ReAct, 第3页]。")]
        out = await agent.manage_node(make_state("把刚才的回答存成笔记", "把关于 ReAct 的回答存成笔记", history))
        name, args = first_call(out)
        ok = name == "save_note" and args.get("paper") == "ReAct" and "[ReAct, 第3页]" in args.get("content", "")
        check("存笔记 → save_note，保留出处", ok, f"{name} {args}")

    print(f"★ 6.6 第 1 步：{sum(results)}/{len(results)}")


asyncio.run(main())