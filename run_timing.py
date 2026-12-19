# 7.4 端到端耗时：老题 25 道走完整的图（包括生成回答），日志写进 logs/timing.jsonl
# 跑完运行：python stats_log.py logs/timing.jsonl
# 中途出错重新运行会接着跑，没跑完的那道题会重做
import asyncio
import json
import os
import time
from langchain.mcp import MCPAdapter
import library_client as client
import run_log
import agent

run_log.LOG_PATH = "logs/timing.jsonl"     # 单独的日志，不和平时聊天的混在一起


# 已经跑完的题（日志里这道题有 remember 那一行，说明走完了）
# 没跑完的题留下的半截日志删掉，重新运行时这道题从头做
def load_done():
    if not os.path.exists(run_log.LOG_PATH):
        return []
    with open(run_log.LOG_PATH, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip() != ""]
    done = []
    for line in lines:
        if line["node"] == "remember" and line["thread_id"] not in done:
            done.append(line["thread_id"])
    keep = [line for line in lines if line["thread_id"] in done]
    with open(run_log.LOG_PATH, "w", encoding="utf-8") as f:
        for line in keep:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return done


async def main():
    with open("eval_questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)
    done = load_done()
    print(f"共 {len(questions)} 道，已跑完 {len(done)} 道")

    transport = client.make_transport("backup_9papers")     # 和评测一样，用 9 篇的备份库
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)
        for q in questions:
            if q["id"] in done:
                continue
            config = {"configurable": {"thread_id": q["id"]}}   # 每道题一个 thread_id，记忆互不影响
            result = await agent.graph.ainvoke(
                {"user_input": q["question"], "retries": 0, "work_messages": [], "steps": 0}, config)
            print(f"{q['id']}  意图 {result['intent']}  回答前 30 字：{result['answer'][:30]}")
            time.sleep(5)                                        # 放慢一点，减少撞上每分钟次数限制

    print(f"★ 跑完了，运行 python stats_log.py {run_log.LOG_PATH} 看统计")


asyncio.run(main())