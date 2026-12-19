# 7.2 统计运行日志：按「一轮对话」分组，算耗时、模型调用、工具调用。只读文件，不调模型
# python stats_log.py                       读 logs/run.jsonl
# python stats_log.py logs/xxx.jsonl        读指定的日志
import json
import sys

LOG_PATH = "logs/run.jsonl"
if len(sys.argv) > 1:
    LOG_PATH = sys.argv[1]

ENDINGS = ["answer", "no_answer", "chat", "summarize", "manage", "give_up"]   # 一轮最后走到哪


# 读日志，一行变一个字典
def load_lines(path):
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() != "":
                lines.append(json.loads(line))
    return lines


# 按轮分组：碰到 understand 就开一个新组
def split_turns(lines):
    turns = []
    for line in lines:
        if line["node"] == "understand":
            turns.append([])
        if len(turns) > 0:          # 文件开头万一不是 understand，前面的几行不要
            turns[-1].append(line)
    return turns


# 这个节点调了几次模型（日志里没记，按节点推出来）
def count_llm(line):
    node = line["node"]
    if node in ["understand", "rewrite", "answer", "chat", "manage", "compress"]:
        return 1
    if node == "summarize":
        return line["tools"].count("get_paper_text")   # 每总结一篇调 1 次
    if node == "grade":
        if line["seconds"] < 0.1:   # far：粗筛直接挡掉，没问模型，耗时几乎是 0
            return 0
        return 1
    return 0                        # retrieve、tools、remember、no_answer、give_up 不调模型


# 一轮最后走到了哪
def ending_of(turn):
    for line in turn:
        if line["node"] in ENDINGS:
            return line["node"]
    return "没走完"


lines = load_lines(LOG_PATH)
turns = split_turns(lines)
print(f"日志 {LOG_PATH}：{len(lines)} 行，{len(turns)} 轮")
if len(turns) == 0:
    print("没有完整的一轮，先用 agent.py 问几句")
    exit()

# ---------- 每一轮 ----------
print("\n===== 每一轮 =====")
turn_seconds = []
turn_llm = []
turn_tools = []
turn_rewrites = []
by_ending = {}        # 结局 → 这类轮的耗时列表
for i, turn in enumerate(turns, start=1):
    seconds = round(sum(line["seconds"] for line in turn), 2)
    llm = sum(count_llm(line) for line in turn)
    tools = sum(len(line["tools"]) for line in turn)
    rewrites = len([line for line in turn if line["node"] == "rewrite"])
    ending = ending_of(turn)
    turn_seconds.append(seconds)
    turn_llm.append(llm)
    turn_tools.append(tools)
    turn_rewrites.append(rewrites)
    by_ending.setdefault(ending, []).append(seconds)
    nodes = " → ".join(line["node"] for line in turn)
    print(f"第 {i} 轮  {seconds:.2f} 秒  模型 {llm} 次  工具 {tools} 次  改写 {rewrites} 次  [{turn[0]['thread_id']}]  {nodes}")

# ---------- 每个节点 ----------
print("\n===== 每个节点（按总耗时排）=====")
node_seconds = {}     # 节点名 → 每次的耗时列表
for line in lines:
    node_seconds.setdefault(line["node"], []).append(line["seconds"])
total = sum(turn_seconds)
rows = sorted(node_seconds.items(), key=lambda item: sum(item[1]), reverse=True)
for node, secs in rows:
    share = sum(secs) / total * 100 if total > 0 else 0
    print(f"{node:<11} {len(secs):>3} 次  平均 {sum(secs) / len(secs):>5.2f} 秒  合计 {sum(secs):>6.2f} 秒  占 {share:>4.1f}%")

# ---------- 工具 ----------
print("\n===== 工具调用 =====")
tool_count = {}
for line in lines:
    for t in line["tools"]:
        tool_count[t] = tool_count.get(t, 0) + 1
for t, c in sorted(tool_count.items(), key=lambda item: item[1], reverse=True):
    print(f"{t:<15} {c} 次")

# ---------- 按结局 ----------
print("\n===== 按结局 =====")
for ending, secs in by_ending.items():
    print(f"{ending:<10} {len(secs)} 轮  平均 {sum(secs) / len(secs):.2f} 秒  最长 {max(secs):.2f} 秒")

n = len(turns)
slowest = turn_seconds.index(max(turn_seconds)) + 1
print()
print(f"★ {n} 轮  平均每轮 {total / n:.2f} 秒（最慢第 {slowest} 轮 {max(turn_seconds):.2f} 秒）"
      f"  模型 {sum(turn_llm) / n:.1f} 次  工具 {sum(turn_tools) / n:.1f} 次  改写 {sum(turn_rewrites) / n:.1f} 次")