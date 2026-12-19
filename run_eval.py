# 评测脚本。6.5 起通过 MCP 服务端检索，固定用 backup_9papers 里的 9 篇论文
import asyncio
import json        # 读题目文件、把结果写成 JSON 文件
import os          # os.path.exists 检查结果文件是否已存在；os.makedirs 建 eval_results 文件夹
import time
from langchain.mcp import MCPAdapter
from langchain_core.messages import HumanMessage, AIMessage   # 把题目里的历史转成 LangChain 的消息
import library_client as client   # 连服务端、检索
import agent       # 用里面的 understand_node、retrieve_node、grade_node、rewrite_node、route，和 agent.py 同一套逻辑

MODE = "full"      # 开关：base 是基线（只检索一次），loop 是闭环（检索 → 判断 → 改写 → 再检索），full 是完整流程（先 understand 再走闭环）
LOOP_RUN = 7       # 闭环第几次运行：文件存在就读，不存在就跑一次新的并存成这个编号
FULL_RUN = 6       # 完整流程第几次运行，规则和 LOOP_RUN 一样（1–3 是阶段 5 的，4–6 是换成 MCP 以后的，阶段 7 的最终评测用 4、5、6）
TRY = False        # True：试跑，只做头尾各 2 道题，存到单独的文件；False：正式跑全部题

if MODE == "loop":
    RAW_PATH = f"eval_results/raw_results_loop_{LOOP_RUN}.json"
elif MODE == "base":
    RAW_PATH = "eval_results/raw_results.json"
elif MODE == "full":
    RAW_PATH = f"eval_results/raw_results_full_{FULL_RUN}.json"

if TRY:
    RAW_PATH = f"eval_results/try_{MODE}.json"
PART_PATH = RAW_PATH.replace(".json", "_part.json")   # 跑到一半的结果，重新运行会接着跑


# ========== 第一部分：拿到 all_results（文件存在就读，不存在就检索） ==========

# 读题目：老题 25 道都要；full 模式再加上新题里要检索的 16 道
def load_questions():
    with open("eval_questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)
    if MODE == "full":
        with open("eval_questions_v2.json", "r", encoding="utf-8") as f:
            new_questions = json.load(f)
        for q in new_questions:
            if q["answerable"] is not None:  # 要检索的才留下
                questions.append(q)
    if TRY:
        questions = questions[:2] + questions[-2:]
    return questions


# 去掉每块的原文，存档只留论文、页码、距离
def short_chunks(chunks):
    result = []
    for c in chunks:
        result.append({"paper": c["paper"], "page": c["page"], "score": c["score"]})
    return result


# 检索 → 判断 → 改写，一直转到 answer 或 no_answer。返回每次检索用的问题、每次的第一名距离、最后去哪
async def run_loop(state):
    queries = []
    scores = []
    while True:
        # update：没有这个键就加上，有这个键就覆盖
        state.update(await agent.retrieve_node(state))
        state.update(agent.grade_node(state))
        queries.append(state["query"])
        scores.append(state["chunks"][0]["score"])
        next_step = agent.route(state)
        if next_step == "rewrite":
            state.update(agent.rewrite_node(state))
        else:
            return queries, scores, next_step


# base 模式做一道题：只检索一次
async def run_base_question(q):
    chunks = await client.search(q["question"], 5)
    print(f"{q['id']}  {chunks[0]['score']:.3f}  {chunks[0]['paper']} 第{chunks[0]['page']}页")
    return {"id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "paper": q["paper"],                # 从原题抄：正确的论文
            "pages": q["pages"],                # 从原题抄：正确的页
            "top_score": chunks[0]["score"],    # 第一名的距离
            "results": short_chunks(chunks),
            "lang": q["lang"],
            "named": q["named"],
            "evidence": q["evidence"],
            }


# loop 模式做一道题：直接用题目走闭环，不经过 understand
async def run_loop_question(q):
    state = {"question": q["question"], "query": q["question"], "retries": 0}
    queries, scores, next_step = await run_loop(state)
    print(f"{q['id']}  检索 {len(scores)} 次  最后距离 {scores[-1]:.3f}  → {next_step}")
    return {"id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "paper": q["paper"],
            "pages": q["pages"],
            "top_score": scores[-1],   # 最后一次检索的第一名距离
            "results": short_chunks(state["chunks"]),
            "lang": q["lang"],
            "named": q["named"],
            "evidence": q["evidence"],
            "queries": queries,        # 每次检索用的问题
            "scores": scores,          # 每次检索的第一名距离
            "decision": next_step,     # 最后去 answer 还是 no_answer
            }


# full 模式做一道题：先 understand，是 ask 才走闭环
async def run_full_question(q):
    messages = []
    if "user_input" in q:              # 新题，带历史和摘要
        user_input = q["user_input"]
        summary = q["summary"]
        for m in q["history"]:
            if m["role"] == "user":
                messages.append(HumanMessage(content=m["text"]))
            elif m["role"] == "assistant":
                messages.append(AIMessage(content=m["text"]))
    else:                              # 老题，只有一句话
        user_input = q["question"]
        summary = ""

    state = {"user_input": user_input, "messages": messages, "retries": 0}
    if summary != "":                  # 有摘要才放
        state["summary"] = summary
    state.update(await agent.understand_node(state))

    if state["intent"] == "ask":
        queries, scores, next_step = await run_loop(state)
    else:
        queries = []
        scores = []
        next_step = state["intent"]    # 没走检索，记下它去了哪个分支
        state["chunks"] = []

    print(f"{q['id']}  意图 {state['intent']}  检索 {len(scores)} 次  → {next_step}")
    time.sleep(5)                      # 放慢一点，减少撞上每分钟次数限制
    return {"id": q["id"],
            "q": q,                          # 整道题抄一份，标准答案都在里面
            "intent": state["intent"],       # 模型判断的意图
            "papers": state["papers"],       # 模型认出的论文
            "question": state["question"],   # 补全后的问题
            "queries": queries,              # 每次检索用的问题
            "scores": scores,                # 每次检索的第一名距离
            "results": short_chunks(state["chunks"]),   # 最后一次检索到的块
            "decision": next_step,           # 最后去了哪
            }


# 连上服务端，把题目一道一道做完。每做完一题就存进 PART_PATH，断了重新运行会接着跑
async def run_questions(questions):
    all_results = []
    if os.path.exists(PART_PATH):
        with open(PART_PATH, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        print(f"接着上次的跑，已完成 {len(all_results)}/{len(questions)}")
    done_ids = [r["id"] for r in all_results]

    transport = client.make_transport("backup_9papers")     # 评测固定用 9 篇的备份库
    async with MCPAdapter(transport) as adapter:
        await client.load_tools(adapter)
        for q in questions:
            if q["id"] in done_ids:
                continue
            if MODE == "base":
                result = await run_base_question(q)
            elif MODE == "loop":
                result = await run_loop_question(q)
            elif MODE == "full":
                result = await run_full_question(q)
            all_results.append(result)
            with open(PART_PATH, "w", encoding="utf-8") as f:
                f.write(json.dumps(all_results, indent=2, ensure_ascii=False))
    return all_results


if os.path.exists(RAW_PATH) and not TRY:
    print(f"读取已有结果：{RAW_PATH}")
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        all_results = json.load(f)
else:
    os.makedirs("eval_results", exist_ok=True)
    all_results = asyncio.run(run_questions(load_questions()))
    # 全部跑完才写正式文件，算分不会拿到半截成绩
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        f.write(json.dumps(all_results, indent=2, ensure_ascii=False))
    os.remove(PART_PATH)
    print(f"已保存到 {RAW_PATH}，共 {len(all_results)} 道题")

if TRY:
    print(f"★ 试跑完成：{len(all_results)}/4 道题")
    exit()


# full 模式的算分单独放在 score_full.py，下面的算分只给 base 和 loop 用
if MODE == "full":
    print(f"full 模式共 {len(all_results)} 道题，算分请运行 score_full.py")
    exit()


# ========== 第二部分：算分 ==========

print()
print(f"===== 成绩（MODE={MODE}，文件 {RAW_PATH}）=====")

# ---- 命中率：基线存了前 5 块，闭环只有前 3 块（agent 默认 k=3）----
if MODE == "base":
    k_list = [3, 5]
elif MODE == "loop":
    k_list = [3]

for k in k_list:
    total = 0
    paper_hit = 0
    page_hit = 0
    paper_miss = []  # 论文没命中的题号
    page_miss = []   # 页没命中的题号
    for result in all_results:
        if not result["answerable"]:
            continue
        total += 1
        papers = [c["paper"] for c in result["results"][:k]]
        if result["paper"] in papers:
            paper_hit += 1
        else:
            paper_miss.append(result["id"])
        found = False
        for c in result["results"][:k]:
            if c["paper"] == result["paper"] and c["page"] in result["pages"]:
                found = True
                break
        if not found:
            page_miss.append(result["id"])
        else:
            page_hit += 1

    print(f"k={k}  论文级命中 {paper_hit}/{total}  没命中：{paper_miss}")
    print(f"k={k}  页级命中   {page_hit}/{total}  没命中：{page_miss}")


# ---- 拒答 ----
if MODE == "base":
    # 基线只检索一次，阈值不影响检索结果，所以可以拿存好的距离扫不同阈值
    for t in [0.40, 0.45, 0.50, 0.55, 0.60]:
        answerable_total = 0
        reject_total = 0
        wrong_reject = 0
        right_reject = 0
        wrong_reject_ids = []
        for result in all_results:
            if result["answerable"]:
                answerable_total += 1
            else:
                reject_total += 1
            if result["top_score"] > t and result["answerable"]:
                wrong_reject += 1
                wrong_reject_ids.append(result["id"])
            if result["top_score"] > t and not result["answerable"]:
                right_reject += 1

        print(f"阈值 {t:.2f}  误拒 {wrong_reject}/{answerable_total}  拒答正确 {right_reject}/{reject_total}  误拒的题：{wrong_reject_ids}")

elif MODE == "loop":
    # 闭环里阈值决定要不要改写，换阈值就要重跑，所以不扫阈值，直接看 decision
    answerable_total = 0
    reject_total = 0
    right_reject = 0
    wrong_reject_ids = []  # 能答却被拒
    miss_reject_ids = []   # 该拒却放进了 answer
    rewrite_count = 0      # 一共改写了几次 = 一共多调了几次模型

    for result in all_results:
        rewrite_count += len(result["queries"]) - 1   # 第一次检索用原问题，不算改写

        if result["answerable"]:
            answerable_total += 1
            if result["decision"] == "no_answer":
                wrong_reject_ids.append(result["id"])
        else:
            reject_total += 1
            if result["decision"] == "no_answer":
                right_reject += 1
            else:
                miss_reject_ids.append(result["id"])

    print(f"判断方式 {agent.GRADE_MODE}（score 阈值 {agent.THRESHOLD}，llm 粗筛线 {agent.GATE}）")
    print(f"误拒 {len(wrong_reject_ids)}/{answerable_total}  误拒的题：{wrong_reject_ids}")
    print(f"拒答正确 {right_reject}/{reject_total}  漏拒的题：{miss_reject_ids}")
    print(f"改写次数 {rewrite_count}")