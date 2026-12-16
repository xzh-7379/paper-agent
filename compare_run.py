# 对比两次闭环评测，看哪些题的结果变了。只读文件，不调模型，不花额度。
import json

OLD = 6   # 旧成绩：阶段 4 的 llm 版
NEW = 7   # 新成绩：5.3 改过 grade 提示词之后


def load(n):
    with open(f"eval_results/raw_results_loop_{n}.json", "r", encoding="utf-8") as f:
        return json.load(f)


# 一道题对不对：该答的要走到 answer，该拒的要走到 no_answer
def decision_ok(r):
    if r["answerable"]:
        return r["decision"] == "answer"
    return r["decision"] == "no_answer"


# 前 3 块里有没有正确的论文
def paper_hit(r):
    for c in r["results"][:3]:
        if c["paper"] == r["paper"]:
            return True
    return False


# 前 3 块里有没有正确的页（论文和页要在同一块上对上）
def page_hit(r):
    for c in r["results"][:3]:
        if c["paper"] == r["paper"] and c["page"] in r["pages"]:
            return True
    return False


old_by_id = {}
for r in load(OLD):
    old_by_id[r["id"]] = r

worse = []    # 变差的题
better = []   # 变好的题

print(f"===== 第 {OLD} 次 → 第 {NEW} 次，只列有变化的题 =====")
for new in load(NEW):
    old = old_by_id[new["id"]]

    checks = [("判断", decision_ok(old), decision_ok(new))]
    if new["answerable"]:     # 该拒的题没有正确论文，不看命中
        checks.append(("论文命中", paper_hit(old), paper_hit(new)))
        checks.append(("页命中", page_hit(old), page_hit(new)))

    for name, old_ok, new_ok in checks:
        if old_ok and not new_ok:
            print(f"变差  {new['id']}  {name}：对 → 错  {new['question']}")
            worse.append(f"{new['id']} {name}")
        elif new_ok and not old_ok:
            print(f"变好  {new['id']}  {name}：错 → 对  {new['question']}")
            better.append(f"{new['id']} {name}")

    if len(old["queries"]) != len(new["queries"]):
        print(f"次数  {new['id']}  检索次数 {len(old['queries'])} → {len(new['queries'])}（只是提醒，不算对错）")

print()
print(f"★ 变差 {len(worse)} 项：{worse}")
print(f"★ 变好 {len(better)} 项：{better}")
if len(worse) == 0:
    print("★ 结论：成绩没掉")
else:
    print("★ 结论：有题变差，把上面的输出和 run_eval.py 的输出一起贴出来")