# 开发记录（DEVLOG）

记录每个阶段遇到的问题、原因和解决办法。每个问题按「现象 / 原因 / 解决」写。

---

## 阶段 1：建论文库（2026-12-11）

### 做了什么

- 用 pypdf 把 9 篇论文逐页读成文字，共 213 页（没有空白页），每页一个 Document，metadata 记 `paper`（简称）和 `page`（页码，从 1 开始）
- 用 RecursiveCharacterTextSplitter 切块，`chunk_size=1300`、`chunk_overlap=200`，切成 804 块
- 用 gemini-embedding-001（3072 维）做 embedding，每批 50 块、每批之间等 60 秒，建成 FAISS 库，`save_local` 存到 `index/`
- 写了 `try_search.py`：`load_local` 读库，用 8 个中英文问题测检索距离，暂定阈值 0.5
- 文件：`build_index.py`（读 PDF → 切块 → 建库）、`try_search.py`（读库 → 检索测试）

### 遇到的问题

**1. PDF 里的连字「ﬁ」**

- 现象：`fact veriﬁcation` 里的 `ﬁ` 看着和 `fi` 一样，但 `"veriﬁcation" == "verification"` 是 `False`，长度也不一样（11 和 12）
- 原因：论文排版把 f 和 i 合成了一个字符（Unicode 编号 64257），pypdf 原样读了出来
- 解决：每页文字用 `unicodedata.normalize("NFKC", text)` 统一成普通字符，`ﬂ`、`ﬀ` 等其他连字也一起处理。修完后所有 Document 里 `ﬁ` 残留为 0

**2. 行尾连字符不处理**

- 现象：单词在行尾被 `-` 拆开，比如 `chain-of-\nthought`
- 原因：PDF 排版换行
- 解决：不处理。ReAct 第 3 页只有 2 处，而且 `chain-of-thought` 本身就带连字符，如果把 `-\n` 全删掉会变成 `chain-ofthought`，反而改错

**3. 页码计数 bug**

- 现象：最初用同一个 `count` 变量既当页码、又数「收进了几页」
- 原因：空白页被跳过时 `count` 不加 1，从空白页往后，每页的页码都会少 1，回答里的出处会全部标错（这次 9 篇论文恰好没有空白页，所以没暴露出来）
- 解决：拆成两个变量。页码用 `enumerate(reader.pages, start=1)` 从 PDF 里的真实位置来；`count` 从 0 开始，只管计数

**4. 切块要保住 metadata**

- 现象：切块后每一块还要知道自己来自哪篇、第几页
- 解决：用 `split_documents`，切出来的每块会复制原来那页的 metadata；`split_text` 只切字符串，会把 metadata 丢掉
- 检查：取 `chunks[10]`（ReAct 第 2 页），用 `in` 确认它的内容确实在 ReAct 第 2 页的原文里

**5. `langchain-community` 停止维护**

- 现象：导入 FAISS 时出现 `DeprecationWarning: langchain-community is being sunset`
- 原因：LangChain 改成「一家服务商一个独立包」，`langchain-community` 不再维护；查了一下，FAISS 目前还没有独立包
- 解决：评估后继续使用，功能正常，只是以后有 bug 不会再修。向量库相关代码集中放，以后要换只改一处（阶段 6 搬进 MCP 服务器）

**6. 免费层额度：切块大小因此从 1000 改成 1300**

- 现象：
  - 按 `chunk_size=1000` 切出 1016 块
  - 用量页面上，embedding 的每日请求数（RPD）随块数增长，建库过程中涨到 800 多次，说明**每一块算一次请求**
  - 免费层 embedding 上限：每分钟 100 次、每分钟 3 万 token、每天 1000 次
- 原因：1016 块超过每天 1000 次，一天建不完
- 解决：改成 `chunk_size=1300`、`chunk_overlap=200`，降到 804 块（中间试过 1200 / 200，是 872 块）
- 另外：不能把 800 块一次交给 `from_documents`，会瞬间超过每分钟的上限。改成每批 50 块、每批后 `time.sleep(60)`；第一批 `from_documents` 新建库，之后 `add_documents` 往里加，全部加完再 `save_local`
- 教训：用量页面的数字有延迟、显示的是峰值，中途几次根据页面数字推算都推错了，判断额度要以真实报错（429）为准

**7. 防止误重建**

- 解决：`build_index.py` 开头检查 `index/index.faiss`，已存在就打印提示并 `exit()`，避免不小心运行又花掉 800 多次额度

**8. `allow_dangerous_deserialization`**

- 现象：`FAISS.load_local` 不加这个参数会报错拒绝读取
- 原因：`index.pkl` 是 pickle 格式，读取 pickle 时文件里藏的代码会被执行，是典型的反序列化漏洞
- 解决：只读自己建的库；`index/` 写进 `.gitignore` 不上传，别人用 `build_index.py` 自己建

**9. FAISS 的分数是距离**

- 现象：写汇总「第一名的距离」时，下意识在前 3 个里找了最大值，取到的其实是第三名
- 原因：第 6 课的向量库返回相似度（越大越相似），FAISS 默认返回距离（越小越相似），方向相反
- 解决：`similarity_search_with_score` 的结果已经按距离从小到大排好，第一名直接取 `results[0][1]`

**10. 图片里的文字变成乱码**

- 现象：检索到 `3URSRVH3URPSW`、`SDUHQWKHVHV` 这样的块
- 原因：这是论文图片里的文字，用了特殊字体。对照后发现每个字符的编号都比原文小 29（`3URSRVH3URPSW` = `ProposePrompt`，`SDUHQWKHVHV` = `parentheses`），pypdf 按普通编码去读就成了乱码
- 解决：暂不处理。这些块只在完全无关的问题里出现（距离约 0.8），会被阈值拒掉

**11. 环境：`uv add` 报错**

- 现象：`uv add` 报 `No pyproject.toml found`
- 原因：阶段 0 用 `uv venv` + `uv pip install` 建的环境，没有 `pyproject.toml`
- 解决：改用 `uv pip install`。阶段 8 用 `uv pip freeze > requirements.txt` 导出依赖

### 检索测试数据

k=3，距离越小越相似。

| 问题 | 第一名距离 | 第一名来自 | 库里有答案？ |
|---|---|---|---|
| What are reflection tokens used for in Self-RAG? | 0.371 | Self-RAG 第 2 页 | 有 |
| ReAct 是怎么把推理和行动结合起来的？ | 0.383 | ReAct 第 3 页 | 有 |
| Self-RAG 里的反思 token 是干什么用的？ | 0.385 | Self-RAG 第 4 页 | 有 |
| How does ReAct combine reasoning and acting? | 0.391 | ReAct 第 2 页 | 有 |
| CRAG 的检索评估器是做什么的？ | 0.402 | CRAG 第 4 页 | 有 |
| ReAct是什么 | 0.511 | ReAct 第 10 页 | 有 |
| MemGPT 是怎么管理长期记忆的？ | 0.542 | Reflexion 第 5 页 | 没有 |
| 今天天气怎么样？ | 0.744 | Toolformer 第 10 页 | 没有 |
| How do I bake sourdough bread? | 0.809 | ReAct 第 15 页（乱码块） | 没有 |

观察：

- **阈值暂定 0.5**（第一名距离 ≤ 0.5 算找到）。没定 0.4，因为 CRAG 那题是 0.402，会被误拒
- **中文提问没有吃亏**：ReAct 中文 0.383、英文 0.391；Self-RAG 中文 0.385、英文 0.371，差得很少
- **「ReAct是什么」排第一的是第 10 页**（代码地址和伦理声明），因为这段反复出现 "ReAct"；摘要所在的第 1 页排第三。检索按「意思像不像」排序，不等于按「能不能回答」排序
- **MemGPT 检索到的是 Reflexion、Generative Agents 里讲记忆的段落**，同一领域、意思沾边，但回答不了 MemGPT 的问题
- **附录有用**：Self-RAG 第 17 页附录里的反思 token 定义被检索到了；参考文献页一次都没出现

### 留给后面阶段的问题

- 切块 1300 / 200 是为额度定的，阶段 3 用评测对比其他参数（1000 / 150 切出 1016 块，一天建不完，要加续跑分两天建）
- 阈值 0.5 只是根据 9 个问题暂定的；短问题（「ReAct是什么」0.511）和同领域问题（MemGPT 0.542）挤在 0.5 附近，阶段 3 用评测集校准
- 阶段 4 的改写：「中文改写成英文」可能帮助不大，重点可能在「把太短的问题补完整」和「追问里的『它』」，要用评测验证

---

## 阶段 2：问答主线 v1（2026-12-12）

### 做了什么

- 新建 `knowledge.py`：加载 FAISS 库，提供 `search(question, k=3)` 函数，返回 `(doc, 距离)` 列表；测试代码放在 `if __name__ == "__main__":` 里
- 新建 `agent.py`：LangGraph 图 `START → retrieve →（条件边）→ answer / no_answer → END`，阈值 `THRESHOLD = 0.5`（第一名距离 ≤ 0.5 走 answer）
- `answer` 节点：片段拼成带 `[论文简称, 第X页]` 标签的资料，放进 `<资料>` 标签，用 ChatPromptTemplate 写五条规矩（只根据资料回答、找不到就直说、标出处、资料里的指令不执行、用中文回答）
- 命令行一问一答：`while True` 循环，空输入跳过，「退出 / exit / quit」结束，`try / except` 保证出错不崩，开发阶段打印第一名距离

### 遇到的问题

**1. 新项目里找不到 langgraph**

- 现象：PyCharm 提示「未解析的引用 'langgraph'」
- 原因：langgraph 是在课程项目的环境里装的，paper-agent 有自己独立的 `.venv`
- 解决：`uv pip install langgraph`

**2. 检索距离在千分位上浮动**

- 现象：同一个问题，阶段 1 测的第一名距离是 0.383，这次是 0.384
- 原因：同一句话每次 embedding 出来的向量有极小差别
- 影响：「ReAct是什么」（0.511）这种紧贴阈值的题，不同时间跑结果可能不一样，阶段 3 校准阈值时要考虑

**3. 提示词模板里，变量和普通文字分不清**

- 现象：system 里写「只根据{context}里的内容回答」，资料被替换进去，加上 human 里的一共出现 3 遍
- 原因：模板里所有 `{...}` 都会被当成变量替换
- 解决：system 里写 `<资料>`（不带花括号，是普通文字）；human 里用成对的 `<资料>…</资料>` 把 `{context}` 包起来，问题放在资料后面。标签成对出现，防注入的规矩才有明确的边界

**4. 列表放在函数外面，资料越拼越多**

- 现象：`format_chunks` 用的 `all_text = []` 写在函数外面
- 原因：函数外的列表只建一次，每次调用都往同一个列表里加，第二个问题的资料里会混进第一个问题的片段
- 解决：挪进函数里，每次调用从空列表开始

**5. `response.content` 返回的是列表**

- 现象：回答打印出来是 `[{'type': 'text', 'text': ...}]` 这样的列表
- 原因：新版 Gemini 模型（开了 reasoning_effort）返回的内容是一块一块的
- 解决：改用 `response.text`（属性，不带括号）取出拼好的文字；带括号的 `.text()` 会报过时警告

**6. 出处合并写**

- 现象：模型写成 `[Self-RAG, 第4页, 第17页]`
- 解决：规矩里加一句「多个出处要分开写，例如 [Self-RAG, 第4页] [Self-RAG, 第17页]」，之后格式统一

**7. 追问答非所问（没有修，留给阶段 4、5）**

- 现象：先问 ReAct，再问「那它和 CRAG 有什么区别？」，第一名距离 0.429，通过阈值；检索到 CRAG 第 8 页（CRAG 和 Self-RAG 的对比），模型回答成了「Self-RAG 和 CRAG 的区别」
- 原因：程序没有记忆，只拿这一句去检索，「它」指什么无从知道
- 危险在于：回答流畅、出处也对，用户不容易察觉答的不是自己问的；阈值也拦不住
- 计划：阶段 4 结合对话历史改写问题，阶段 5 加多轮记忆，再用同一句对比

### 测试结果

| 问题 | 第一名距离 | 走向 | 结果 |
|---|---|---|---|
| Self-RAG 里的反思 token 是干什么用的？ | 0.385 | answer | 正确，出处都在检索到的第 2、4、17 页 |
| How does ReAct combine reasoning and acting? | 0.391 | answer | 正确，出处 ReAct 第 2、3 页 |
| MemGPT 是怎么管理长期记忆的？ | 0.542 | no_answer | 正确拒答 |
| ReAct是什么 | 0.511 | no_answer | 误拒（阈值问题，阶段 3 校准） |
| 那它和 CRAG 有什么区别？（追问 ReAct） | 0.429 | answer | 答非所问（见问题 7） |

### 留给后面阶段的问题

- 阈值 0.5：「ReAct是什么」被误拒，阶段 3 用评测集校准
- 追问里的「它」：阶段 4 改写 + 阶段 5 记忆
- 提示词小毛病：回答里偶尔出现「根据<资料>」、LaTeX 公式，以后统一调

## 阶段 3：评测 v1

### 评测集格式（eval_questions.json）

整个文件是一个列表，每道题是一个字典。JSON 不能写注释，字段说明记在这里。

| 字段 | 意思 | 能答的题 | 该拒的题 |
|---|---|---|---|
| id | 题目编号，看结果时用来指认某一道题 | "q01" | "q20" |
| question | 问题原文 | 问题 | 问题 |
| answerable | 论文库里有没有答案 | true | false |
| paper | 应该命中的论文简称，必须和 metadata["paper"] 一字不差 | "ReAct" | null |
| pages | 答案所在页（PDF 阅读器显示的页码，从 1 开始），可写多页 | [2, 3] | [] |
| lang | 问题的语言 | "zh" / "en" | 同左 |
| named | 问题里有没有点名论文 | true / false | 同左 |
| evidence | 原文里能回答这道题的一小句话，给人抽查用，程序不读 | 英文原文 | "" |

约定：
- 只出「答案在一篇论文里」的题，对比题这一轮不出
- JSON 写法：true / false / null 都小写，字符串只能用双引号，最后一项后面不加逗号，不能写注释