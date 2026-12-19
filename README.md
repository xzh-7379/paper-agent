# 论文阅读助手（paper-agent）

一个命令行里的论文问答 agent：用中文问论文库里的英文论文，回答标出「哪篇、第几页」；库里没有就直说，可以让它去 arXiv 搜，经你确认后加进论文库。

基于 LangGraph、LangChain、FAISS、MCP 实现，模型用 Gemini API（免费层可以跑）。

## 能做什么

| 你说 | 它做什么 |
|---|---|
| 问论文里的内容 | 检索 → 判断资料够不够 → 回答并标出处，查不到就直说 |
| 要一篇论文的总结 | 读全文，按「研究问题 / 方法 / 实验 / 结论 / 局限」输出，带页码 |
| 管理论文库 | 看库里有哪些论文、去 arXiv 搜论文、加论文进库（要你确认）、存笔记 |
| 打招呼、问它能干嘛 | 简短回应，介绍功能 |

```
你：Self-RAG 里的反思 token 是干什么用的？
助手：……  [Self-RAG, 第3页] [Self-RAG, 第4页]
你：那它和 CRAG 有什么区别？                ← 「它」根据上下文补成 Self-RAG
助手：……（两篇分别检索，对比回答）
你：MemGPT 是怎么管理长期记忆的？
助手：论文库里没有找到相关内容。想找这方面的论文，可以让我去 arXiv 搜……
你：帮我去 arXiv 搜一下 MemGPT
助手：1. MemGPT: Towards LLMs as Operating Systems (2023) (arXiv: 2310.08560) ……
你：把第 1 篇加进库里
⚠ 要执行 add_paper，参数 {'arxiv_id': '2310.08560'}，同意请输入 y：y
助手：已将第 1 篇论文加入论文库。
```

## 架构

两个进程，通过 MCP（stdio）通信：

```
agent.py ── library_client.py ⇄（MCP，stdio）⇄ library_server.py ── knowledge.py
（LangGraph 图，负责「想」）                     （论文库：检索、arXiv、入库、笔记）
```

agent.py 里的图：

```
understand ─┬─ ask：retrieve → grade →（rewrite → retrieve，最多改写 2 次）→ answer / no_answer ─┐
            ├─ summarize ─────────────────────────────────────────────────────────────────┤
            ├─ chat ──────────────────────────────────────────────────────────────────────┼→ remember →（compress）→ 结束
            └─ manage ⇄ tools（加论文前 interrupt），5 次没做完 → give_up ─────────────────────┘
```

关键设计：

- **检索闭环（参考 CRAG）**：检索后先判断资料能不能回答，不能就改写问题再检索。判断分两级：向量距离太远直接拒答、不调模型；否则让模型用结构化输出判断。
- **意图路由 + 指代补全**：入口一次模型调用，把「它」「这篇论文」补成具体名称、判断意图、认出提到的论文；比较几篇论文时每篇分开检索。
- **多轮记忆**：按 thread_id 存档；超过 10 条消息时，把旧对话压成摘要。
- **论文库做成 MCP 服务器**：agent 不直接碰文件，所有读写都经过服务器的工具；别的 MCP 客户端也能接。
- **两层把关**：加论文前人工确认（interrupt），服务器再检查编号格式、是否重复、总数和页数上限；论文内容放在 `<资料>` 标签里，防间接提示注入。
- **运行日志**：每个节点外面包一层，记耗时和调用的工具，写进 `logs/run.jsonl`。

## 怎么运行

需要 Python 3.12、[uv](https://docs.astral.sh/uv/)，以及一个 Gemini API Key（Google AI Studio 免费申请）。

```bash
git clone https://github.com/xzh-7379/paper-agent.git
cd paper-agent
echo "GEMINI_API_KEY=你的Key" > .env
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
python download_papers.py   # 按 papers.json 下载 9 篇论文到 papers/
python build_index.py       # 读 PDF → 切块 → 算向量 → 存到 index/
python agent.py             # 开始对话
```

- `build_index.py` 切出 804 块，每块算一次 embedding。免费层每天 1000 次，所以每批 50 块、等 60 秒，大约 15 分钟建完。`index/` 已经存在时会直接退出，不会重复花额度。
- 对话里输入「新对话」清空记忆，输入「退出」结束。
- 评测脚本固定在 `backup_9papers/` 里的 9 篇论文库上跑（加了新论文，有些题的标准答案就变了）。要自己跑评测，先把建好的 `index/`、`papers/`、`papers.json` 复制一份到 `backup_9papers/`。

## 评测结果

自己出的评测集共 68 道：单轮问答 25 道（能答 20、该拒 5）+ 意图 / 追问 / 对比 43 道。改写有随机性，所以每个版本跑 3 次。

| 指标 | 基线（只看向量距离） | 最终（3 次） |
|---|---|---|
| 论文级命中（前 3 块里有对的论文） | 19/20 | 19/20 × 3 |
| 页级命中 | 18/20 | 19/20 × 3 |
| 误拒（能答的题被拒） | 4/20 | 0 / 1 / 0 |
| 拒答正确（该拒的题拒了） | 4/5 | 5/5 × 3 |
| 追问 10 道 | — | 10/10 × 3 |
| 对比 6 道 | — | 6/6 × 3 |
| 意图识别 43 道 | — | 43 / 43 / 42 |

- 对照组（同样的题不经过意图理解和补全）：追问里该答的 7 道只对 3 道，对比里该答的 5 道只对 1 道。
- 端到端：25 道单轮题走完整的图，平均每问约 10 秒、3.5 次模型调用。
- 题目少，而且是自己出的，数字只说明这几类问题上的变化，不代表通用准确率。

## 文件

| 文件 | 干什么 |
|---|---|
| `agent.py` | 主程序：LangGraph 图和命令行对话 |
| `library_server.py` | 论文库 MCP 服务器，6 个工具 |
| `library_client.py` | 连服务器、调工具 |
| `knowledge.py` | 加载 FAISS 库、检索、读 PDF、算向量入库（只有服务器用） |
| `run_log.py` | 运行日志 |
| `download_papers.py`、`build_index.py` | 下载论文、建向量库 |
| `run_eval.py`、`score_full.py`、`run_route_eval.py`、`run_control.py` | 评测和算分 |
| `run_timing.py`、`stats_log.py` | 测端到端耗时、统计日志 |
| `eval_questions.json`、`eval_questions_v2.json` | 评测集 |
| `DEVLOG.md` | 开发记录：每个阶段遇到的问题和解决办法 |

## 已知不足

- 「CoT是什么」会用 ToT 论文里介绍 CoT 的段落回答，内容对，但出处不是 CoT 论文（CoT 论文正文不用这个缩写）。
- 出处只靠提示词约束，偶尔会标出没检索到的页；改进方向是用程序核对。
- 模型判断偶尔偏严：20 道能答的题里，有 1 道时而通过、时而被拒。
- 管理分支和总结的内容没有自动评测，只做了人工测试。
