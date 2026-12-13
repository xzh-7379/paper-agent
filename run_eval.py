import json        # 读题目文件、把结果写成 JSON 文件
import os          # os.path.exists 检查结果文件是否已存在；os.makedirs 建 eval_results 文件夹
import knowledge   # 用里面的 search() 检索；import 时会自动加载论文库
import agent       # 用里面的 retrieve_node、grade_node、rewrite_node、route，和 agent.py 同一套逻辑

MODE = "loop"      # 开关：base 是基线（只检索一次），loop 是闭环（检索 → 判断 → 改写 → 再检索）
LOOP_RUN = 6       # 闭环第几次运行：文件存在就读，不存在就跑一次新的并存成这个编号

if MODE == "loop":
    RAW_PATH = f"eval_results/raw_results_loop_{LOOP_RUN}.json"
elif MODE == "base":
    RAW_PATH = "eval_results/raw_results.json"


# ========== 第一部分：拿到 all_results（文件存在就读，不存在就检索） ==========

if os.path.exists(RAW_PATH):
    print(f"读取已有结果：{RAW_PATH}")
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        all_results = json.load(f)

else:
    os.makedirs("eval_results", exist_ok=True)

    with open("eval_questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    all_results = []

    for q in questions:
        if MODE == "base":
            results = knowledge.search(q["question"], 5)

            # 把每个 (doc, score) 拆开，只留论文、页码、距离
            chunks = []
            for doc, score in results:
                chunks.append({
                    "paper": doc.metadata["paper"],
                    "page": doc.metadata["page"],
                    "score": float(score),
                })

            all_results.append({"id": q["id"],
                                "question": q["question"],
                                "answerable": q["answerable"],
                                "paper": q["paper"],                # 从原题抄：正确的论文
                                "pages": q["pages"],                # 从原题抄：正确的页
                                "top_score": float(results[0][1]),  # 第一名的距离
                                "results": chunks,                  # 整理好的小字典列表
                                "lang": q["lang"],
                                "named": q["named"],
                                "evidence": q["evidence"],
                                })

            print(f"{q['id']}  {float(results[0][1]):.3f}  {chunks[0]['paper']} 第{chunks[0]['page']}页")

        elif MODE == "loop":
            state = {"question": q["question"], "query": q["question"], "retries": 0}
            queries = []
            scores = []
            while True:  # route 说 rewrite 就改写后再转一圈，否则跳出
                # update：没有这个键就加上，有这个键就覆盖
                state.update(agent.retrieve_node(state))
                state.update(agent.grade_node(state))
                queries.append(state["query"])
                scores.append(float(state["chunks"][0][1]))
                next_step = agent.route(state)
                if next_step == "rewrite":
                    state.update(agent.rewrite_node(state))
                else:
                    break

            chunks = []
            for doc, score in state["chunks"]:
                chunks.append({
                    "paper": doc.metadata["paper"],
                    "page": doc.metadata["page"],
                    "score": float(score),
                })

            all_results.append({"id": q["id"],
                                "question": q["question"],
                                "answerable": q["answerable"],
                                "paper": q["paper"],
                                "pages": q["pages"],
                                "top_score": scores[-1],   # 最后一次检索的第一名距离
                                "results": chunks,
                                "lang": q["lang"],
                                "named": q["named"],
                                "evidence": q["evidence"],
                                "queries": queries,        # 每次检索用的问题
                                "scores": scores,          # 每次检索的第一名距离
                                "decision": next_step,     # 最后去 answer 还是 no_answer
                                })

            print(f"{q['id']}  检索 {len(scores)} 次  最后距离 {scores[-1]:.3f}  → {next_step}")

    # 25 道全跑完才保存，中途出错就什么都不存，不会留下半截文件
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        f.write(json.dumps(all_results, indent=2, ensure_ascii=False))

    print(f"已保存到 {RAW_PATH}，共 {len(all_results)} 道题")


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