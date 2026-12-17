# 阶段 5.6 对照组：16 道新题（追问 10、对比 6）不经过 understand，直接用原话走 loop 流程，
# 再和 full 模式的成绩放在一起比，看阶段 5 的补全问题、分开检索有没有用。
# 每做完一题就存一次，中途断了重新运行同一条命令会接着跑。
# 6.5 起通过 MCP 服务端检索，固定用 backup_9papers。
import asyncio
import json
import os
from langchain.mcp import MCPAdapter
import library_client as client
import agent

ROUNDS = 3

with open("eval_questions_v2.json", "r", encoding="utf-8") as f:
    questions = [q for q in json.load(f) if q["answerable"] is not None]


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ========== 第一部分：跑 loop ==========
# 跑一轮里还没做的题，每做完一题就存一次
async def run_round(path, results):
    done_ids = [r["id"] for r in results]
    transport = client.make_transport("backup_9papers")
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)
        for q in questions:
            if q["id"] in done_ids:
                continue
            # 和 run_eval.py 的 loop 模式一样：question 和 query 都直接用原话，没有历史、没有 papers
            state = {"question": q["user_input"], "query": q["user_input"], "retries": 0}
            queries = []
            while True:
                state.update(await agent.retrieve_node(state))
                state.update(agent.grade_node(state))
                queries.append(state["query"])
                next_step = agent.route(state)
                if next_step == "rewrite":
                    state.update(agent.rewrite_node(state))
                else:
                    break

            chunks = []
            for c in state["chunks"]:
                chunks.append({"paper": c["paper"], "page": c["page"], "score": c["score"]})
            results.append({"id": q["id"], "queries": queries, "results": chunks, "decision": next_step})
            print(f"{q['id']}  「{q['user_input']}」 检索 {len(queries)} 次  → {next_step}")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(results, indent=2, ensure_ascii=False))


for n in range(1, ROUNDS + 1):
    path = f"eval_results/control_{n}.json"
    results = load(path)
    print(f"\n===== 对照组第 {n} 轮，已完成 {len(results)}/{len(questions)} =====")
    if len(results) < len(questions):      # 这一轮跑完了就不用连服务端
        asyncio.run(run_round(path, results))


# ========== 第二部分：和 full 放在一起算分 ==========
# 和 score_full.py 同一个标准：去向对，而且能答的题要把每一篇论文都检索到
def is_right(q, r):
    if not q["answerable"]:
        return r["decision"] == "no_answer"
    if r["decision"] != "answer":
        return False
    found = [c["paper"] for c in r["results"]]
    for p in q["papers"]:
        if p not in found:
            return False
    return True


# 一组成绩：每一轮是 {题号: 对不对}
def get_rounds(name):
    rounds = []
    for n in range(1, ROUNDS + 1):
        by_id = {r["id"]: r for r in load(f"eval_results/{name}_{n}.json")}
        if any(q["id"] not in by_id for q in questions):
            continue     # 这一轮没跑或没跑完，不算
        rounds.append({q["id"]: is_right(q, by_id[q["id"]]) for q in questions})
    return rounds


control = get_rounds("control")
full = get_rounds("raw_results_full")

print(f"\n===== 每道题做对几轮（loop 共 {len(control)} 轮，full 共 {len(full)} 轮）=====")
for q in questions:
    a = sum(r[q["id"]] for r in control)
    b = sum(r[q["id"]] for r in full)
    kind = "该答" if q["answerable"] else "该拒"
    print(f"{q['id']}  {kind}  loop {a}/{len(control)}  full {b}/{len(full)}  {q['user_input']}")


def score_line(rounds, type_name, only_answerable):
    group = [q for q in questions if q["type"] == type_name]
    if only_answerable:
        group = [q for q in group if q["answerable"]]
    return "  ".join(f"{sum(r[q['id']] for q in group)}/{len(group)}" for r in rounds)


print("\n===== 成绩 =====")
for type_name, label in [("followup", "追问"), ("compare", "对比")]:
    print(f"★ {label}          loop  {score_line(control, type_name, False)}   →  full  {score_line(full, type_name, False)}")
    print(f"★ {label}（只看该答）loop  {score_line(control, type_name, True)}   →  full  {score_line(full, type_name, True)}")