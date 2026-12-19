# 阶段 5.6：给 full 模式的结果算分。只读文件，不调模型，不花额度。
# python score_full.py      算第 4、5、6 次（换成 MCP 以后的 3 次，阶段 7 最终评测；没跑的会跳过）
# python score_full.py 0    只算第 0 次（试跑用）
import json
import os
import sys

LOOP = 7   # 老题和哪一次 loop 成绩比

runs = [4, 5, 6]
if len(sys.argv) > 1:
    runs = [int(sys.argv[1])]


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# 老题没有 type 字段
def get_type(r):
    return r["q"].get("type", "old")


# 标准答案里的论文，统一成列表
def gold_papers(r):
    if get_type(r) == "old":
        if r["q"]["paper"] is None:
            return []
        return [r["q"]["paper"]]
    return r["q"]["papers"]


# 去向对不对：能答的要到 answer，该拒的要到 no_answer；走去 summarize 等分支都算错
def decision_ok(answerable, decision):
    if answerable:
        return decision == "answer"
    return decision == "no_answer"


# 标准答案里的每一篇论文是不是都检索到了，缺一篇都不算
def papers_hit(gold, results):
    found = [c["paper"] for c in results]
    for p in gold:
        if p not in found:
            return False
    return True


# 有没有检索到正确的页（论文和页要在同一块上对上）
def page_hit(paper, pages, results):
    for c in results:
        if c["paper"] == paper and c["page"] in pages:
            return True
    return False


# 老题上一版（loop）的成绩
loop_by_id = {}
loop_path = f"eval_results/raw_results_loop_{LOOP}.json"
if os.path.exists(loop_path):
    for r in load(loop_path):
        loop_by_id[r["id"]] = r

stars = []         # 最后统一打印的成绩行
wrong_rounds = {}  # 题号 → 错了几次

for n in runs:
    path = f"eval_results/raw_results_full_{n}.json"
    if not os.path.exists(path):
        print(f"第 {n} 次还没跑，跳过")
        continue
    data = load(path)
    print(f"\n===== 第 {n} 次，共 {len(data)} 题 =====")

    old_yes = old_no = old_paper = old_page = wrong_reject = right_reject = 0
    count = {"followup": [0, 0], "compare": [0, 0]}   # [做对, 总数]
    rewrites = 0

    for r in data:
        q = r["q"]
        t = get_type(r)
        gold = gold_papers(r)
        problems = []
        if len(r["queries"]) > 0:
            rewrites += len(r["queries"]) - 1

        ok = decision_ok(q["answerable"], r["decision"])
        if not ok:
            if r["decision"] == "no_answer":
                problems.append("误拒：能答却拒了")
            elif r["decision"] == "answer":
                problems.append("漏拒：该拒却答了")
            else:
                problems.append(f"走错分支：去了 {r['decision']}")

        if q["answerable"] and not papers_hit(gold, r["results"]):
            problems.append(f"论文没找全：应该有 {gold}")

        if t == "old":
            if q["answerable"]:
                old_yes += 1
                if papers_hit(gold, r["results"]):
                    old_paper += 1
                if page_hit(q["paper"], q["pages"], r["results"]):
                    old_page += 1
                else:
                    problems.append(f"页没命中：应该是第 {q['pages']} 页")
                if not ok:
                    wrong_reject += 1
            else:
                old_no += 1
                if ok:
                    right_reject += 1
            if len(r["papers"]) >= 2:
                print(f"提醒  {r['id']} 被认成多篇论文 {r['papers']}，走了分开检索")
            # 和 loop 比：去向的对错有没有变
            if r["id"] in loop_by_id:
                old_ok = decision_ok(q["answerable"], loop_by_id[r["id"]]["decision"])
                if old_ok and not ok:
                    print(f"变差  {r['id']}  loop 对 → full 错")
                elif ok and not old_ok:
                    print(f"变好  {r['id']}  loop 错 → full 对")
        else:
            count[t][1] += 1
            if len(problems) == 0:
                count[t][0] += 1

        if len(problems) > 0:
            wrong_rounds[r["id"]] = wrong_rounds.get(r["id"], 0) + 1
            user_input = q.get("user_input", q.get("question"))
            blocks = [f"{c['paper']} 第{c['page']}页" for c in r["results"]]
            print(f"错题  {r['id']}  「{user_input}」  {'；'.join(problems)}")
            print(f"        认出的论文 {r['papers']}  检索用的问题 {r['queries']}")
            print(f"        检索到 {blocks}")

    f_ok, f_all = count["followup"]
    c_ok, c_all = count["compare"]
    stars.append(f"★ 第 {n} 次  老题：论文 {old_paper}/{old_yes}  页 {old_page}/{old_yes}  误拒 {wrong_reject}/{old_yes}  拒答 {right_reject}/{old_no}"
                 f" ｜ 追问 {f_ok}/{f_all} ｜ 对比 {c_ok}/{c_all} ｜ 改写 {rewrites} 次")

print("\n===== 成绩 =====")
if len(loop_by_id) > 0:
    yes = [r for r in loop_by_id.values() if r["answerable"]]
    no = [r for r in loop_by_id.values() if not r["answerable"]]
    a = len([r for r in yes if papers_hit([r["paper"]], r["results"])])
    b = len([r for r in yes if page_hit(r["paper"], r["pages"], r["results"])])
    c = len([r for r in yes if not decision_ok(True, r["decision"])])
    d = len([r for r in no if decision_ok(False, r["decision"])])
    print(f"★ loop {LOOP}   老题：论文 {a}/{len(yes)}  页 {b}/{len(yes)}  误拒 {c}/{len(yes)}  拒答 {d}/{len(no)}   （没有 understand 时的成绩）")
for s in stars:
    print(s)
print(f"★ 每题错了几次（共 {len(stars)} 次）：{wrong_rounds}")