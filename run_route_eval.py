# 阶段 5.6：只测 understand 节点（意图、论文、追问补全），不检索、不回答。
# 每一轮的结果单独存成文件：已经跑完的轮直接读，中途报错后重新运行会接着跑。
# 6.5 起论文清单从 MCP 服务端拿，固定用 backup_9papers。
import asyncio
import json
import os
import time
from langchain.mcp import MCPAdapter
from langchain_core.messages import HumanMessage, AIMessage
import library_client as client
import agent

VERSION = "v1"   # 以后改了 understand 的提示词，就换成 v2，不要覆盖旧成绩
ROUNDS = 3       # 一共跑几轮

with open("eval_questions_v2.json", "r", encoding="utf-8") as f:
    questions = json.load(f)


# 把一道题变成 understand 要的 state
def make_state(q):
    messages = []
    for m in q["history"]:
        if m["role"] == "user":
            messages.append(HumanMessage(content=m["text"]))
        else:
            messages.append(AIMessage(content=m["text"]))
    state = {"user_input": q["user_input"], "messages": messages, "retries": 0}
    if q["summary"] != "":
        state["summary"] = q["summary"]
    return state


# 补全后的问题里，该有的词是不是都有（"A|B" 表示有一个就行）
def full_question_ok(q, full_question):
    text = full_question.lower()
    for words in q["must"]:
        found = False
        for word in words.split("|"):
            if word.lower() in text:
                found = True
        if not found:
            return False
    return True


# 跑一轮，返回 {题号: understand 的结果}
async def run_round():
    answers = {}
    transport = client.make_transport("backup_9papers")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)
        for q in questions:
            print(f"--- {q['id']}  {q['user_input']}")
            out = await agent.understand_node(make_state(q))
            answers[q["id"]] = {
                "intent": out["intent"],
                "papers": out["papers"],
                "question": out["question"],
            }
            time.sleep(2)   # 放慢一点，减少撞上每分钟次数限制
    return answers


# 把几轮都做完。已经有文件的轮直接读，不连服务端
async def run_all_rounds():
    all_rounds = []
    for n in range(1, ROUNDS + 1):
        path = f"eval_results/understand_{VERSION}_{n}.json"
        if os.path.exists(path):
            print(f"第 {n} 轮：读取已有结果 {path}")
            with open(path, "r", encoding="utf-8") as f:
                all_rounds.append(json.load(f))
            continue

        print(f"\n===== 第 {n} 轮，共 {len(questions)} 题 =====")
        answers = await run_round()
        with open(path, "w", encoding="utf-8") as f:   # 一轮全跑完才存
            f.write(json.dumps(answers, indent=2, ensure_ascii=False))
        all_rounds.append(answers)
    return all_rounds


os.makedirs("eval_results", exist_ok=True)
all_rounds = asyncio.run(run_all_rounds())   # 几轮共用一次启动


# ========== 算分 ==========
print("\n===== 错题（每一轮分开列）=====")
intent_scores = []
paper_scores = []
full_scores = []
wrong_count = {}    # 题号 → 几轮里错了（一轮里错几项都只算 1 次）
type_scores = {"route": [], "followup": [], "compare": []}   # 三项全对的题数

for n, answers in enumerate(all_rounds, start=1):
    intent_right = 0
    paper_right = 0
    full_total = 0
    full_right = 0
    type_right = {"route": 0, "followup": 0, "compare": 0}
    for q in questions:
        a = answers[q["id"]]
        problems = []

        if a["intent"] == q["intent"]:
            intent_right += 1
        else:
            problems.append(f"意图应该是 {q['intent']}，实际 {a['intent']}")

        if sorted(a["papers"]) == sorted(q["papers"]):   # 只看有哪几篇，不看顺序
            paper_right += 1
        else:
            problems.append(f"论文应该是 {q['papers']}，实际 {a['papers']}")

        if len(q["must"]) > 0:
            full_total += 1
            if full_question_ok(q, a["question"]):
                full_right += 1
            else:
                problems.append(f"补全里应该有 {q['must']}")

        if len(problems) == 0:
            type_right[q["type"]] += 1
        else:
            wrong_count[q["id"]] = wrong_count.get(q["id"], 0) + 1
            print(f"第 {n} 轮  {q['id']}  「{q['user_input']}」→ 补全成「{a['question']}」")
            for p in problems:
                print(f"          {p}")

    intent_scores.append(f"{intent_right}/{len(questions)}")
    paper_scores.append(f"{paper_right}/{len(questions)}")
    full_scores.append(f"{full_right}/{full_total}")
    for t in type_scores:
        total = len([q for q in questions if q["type"] == t])
        type_scores[t].append(f"{type_right[t]}/{total}")

if len(wrong_count) == 0:
    print("没有错题")

print()
print(f"★ 意图准确率   {'  '.join(intent_scores)}")
print(f"★ 论文认对     {'  '.join(paper_scores)}")
print(f"★ 追问补全     {'  '.join(full_scores)}")
print(f"★ 各类题全对   单句 {'  '.join(type_scores['route'])} ｜ 追问 {'  '.join(type_scores['followup'])} ｜ 对比 {'  '.join(type_scores['compare'])}")
print(f"★ 每题错了几轮（共 {len(all_rounds)} 轮）：{wrong_count}")