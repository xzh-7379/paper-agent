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

### 做了什么

- 定评测方法：只测检索层（检索 + 阈值判断），不调对话模型，每道题只花 1 次 embedding；四个指标：论文级命中、页级命中、误拒率、拒答正确率
- 出题：`eval_questions.json` 共 25 道。能答 20 道（9 篇论文每篇 2 道，ReAct、CRAG 各 3 道；10 道不点名；2 道短问题），该拒 5 道（MemGPT、HyDE、Graph of Thoughts、4-bit 量化这 4 道同领域题 + 1 道无关题）；英文 7 道。每道能答的题都用 `evidence` 在原文里核对过页码；4 道同领域拒答题在 9 篇论文全文里搜过名字，确认库里没有
- 写 `run_eval.py`：
  - 第一部分：`eval_results/raw_results.json` 存在就直接读，不存在才检索。每题 `search(question, k=5)`，存第一名距离和前 5 块的论文、页码、距离，并抄一份题目的标注（paper、pages、lang、named）
  - 第二部分：算 k=3、k=5 的论文级 / 页级命中率，再扫阈值 0.40–0.60，算误拒率和拒答正确率
- 定阈值：仍为 0.5（这次有评测数据支撑），agent.py 不用改
- 基线成绩存进 `eval_results/baseline.md`

### 遇到的问题

**1. 检索和算分要分开**

- 现象：算分代码要反复改、阈值要换好几个，如果每次运行都重新检索，每次都花 25 次 embedding
- 解决：检索结果存进 `raw_results.json`，之后只读文件算分。只有改「检索方式」（改写问题、换 embedding 模型、换切块参数）才要重新检索；改阈值不用
- 附带：原始结果里抄了一份题目标注，以后改题目也不会悄悄改掉这份基线的分数

**2. 「已存在就 exit()」的保护会挡住算分**

- 现象：3.4 写的保护是结果文件存在就 `exit()`，算分代码写在后面，第二次运行永远走不到
- 解决：改成 `if 文件存在: 读文件 else: 检索并保存`，两条路都得到 `all_results`，再接算分

**3. FAISS 的距离是 numpy float32，json 存不进去**

- 现象：`json.dump` 会报 `Object of type float32 is not JSON serializable`；直接存 `search()` 返回的 `(Document, 距离)` 也会报 `Document is not JSON serializable`
- 解决：内层循环把每块拆开，只存 `metadata["paper"]`、`metadata["page"]` 和 `float(score)`

**4. 命中要按「题」算，不是按「块」算**

- 现象：最初对前 3 块各判断一次，每对上一块就加 1，一道题最多能加 3 次
- 解决：先看完前 k 块再下结论，一道题只加 1 或记 1 次没命中。论文级用列表推导式取出论文名再 `in`；页级循环每一块，论文和页**在同一块上**同时对上才算，用 `found` 标记 + `break`

**5. 循环里的计数变量要放在外层循环里面**

- 现象：`total` 等变量放在 `for k` 外面，算 k=5 时接着 k=3 的数往上加
- 解决：挪进 `for k` / `for t` 里，每换一个 k 或阈值从 0 开始数

**6. q17：分清是检索没命中，还是标注漏页**

- 现象：q17 论文级命中，页级没命中（标 [4]，检索到 CoT 第 9、2、28、22、19 页）
- 原因：对照原文，这 5 页都只说「小模型不行」，没说为什么；但附录第 16 页（A.1「为什么模型变大能让思维链变好」）能回答，出题时漏标了
- 解决：`pages` 改成 [4, 16]，`eval_questions.json` 和 `raw_results.json` 都改。补标后成绩不变，q17 仍是检索没命中
- 原则：补标只看「这一页单独能不能回答问题」，不看检索到了哪页，否则就是为了分数改答案

**7. q05 打印出 0.500，但没被 0.5 拒掉**

- 原因：实际距离略小于 0.5，打印 `:.3f` 四舍五入成了 0.500
- 影响：这种紧贴阈值的题，千分位一浮动结果就可能变

### 基线成绩（k=3，阈值 0.5）

| 指标 | 成绩 |
|---|---|
| 论文级命中率 | 19/20（95%） |
| 页级命中率 | 18/20（90%） |
| 误拒率 | 4/20（20%） |
| 拒答正确率 | 4/5（80%） |

阈值扫描：

| 阈值 | 误拒 | 拒答正确 |
|---|---|---|
| 0.40 | 12/20 | 5/5 |
| 0.45 | 7/20 | 5/5 |
| 0.50 | 4/20 | 4/5 |
| 0.55 | 2/20 | 2/5 |
| 0.60 | 1/20 | 2/5 |

### 观察

- **检索本身很强，问题主要在阈值**：19/20 前 3 块就找对了论文，但 q04、q08、q11 论文找对了，却被 0.5 挡掉
- **k=5 和 k=3 完全一样**：多看 2 块没多找到任何东西，agent 用前 3 块够了
- **q16「CoT是什么」前 5 块没有 CoT**：CoT 论文正文前几页从不用「CoT」缩写，ReAct 论文里反而常用。被拒其实是好事，放行就会拿 ToT 的资料回答
- **单靠第一名距离分不开能答和该拒**：该拒的 q23（Graph of Thoughts，0.471）比能答的 q10（0.477）、q05（0.500）、q04（0.511）还小。0.45–0.55 这一段两类题混在一起，阈值划在哪里都会切错一边
- **为什么选 0.5**：
  - 比 0.45 少误拒 3 道（q05、q09、q10，都是论文找对了的题）。被拒的题走 no_answer，模型看不到资料，没有补救
  - 漏掉的 q23 还有提示词「资料里找不到就直说」当第二道防线
  - 0.55 会放进 MemGPT、HyDE 这类同领域题，拒答正确率从 4/5 掉到 2/5
- **为什么不选 0.46**：0.454–0.471 之间任何值都能做到误拒 6/20、拒答 5/5，但这只是为卡住 q23 一道题定的，距离还会在千分位浮动，等于背答案

### 留给后面阶段的问题

- 阶段 4 改写：重点看 q16（缩写展开成 chain-of-thought）和 0.45–0.55 这段的题能不能拉开距离；改写后检索结果存成新文件（如 `raw_results_rewrite.json`），和这份基线逐题对比
- 阶段 4 可选实验：让模型判断「资料相关不相关」代替距离阈值，看能不能分开 q23 这类题
- 评测集里还没有追问题（「那它和 CRAG 有什么区别」这种），阶段 4、5 做多轮改写和记忆时要补
- 切块参数对比（1300/200 vs 1000/150）没做，要重建索引、分两天跑，等需要时再做

---

## 阶段 4：检索闭环（2026-12-13）

### 做了什么

- `agent.py` 的图改成闭环：`START → retrieve → grade →（条件边 route）→ answer / rewrite / no_answer`，再加一条 `rewrite → retrieve` 的普通边构成循环
- State 新加 3 个字段：
  - `query`：当前用来检索的问题，rewrite 会改它
  - `grade`：`"good"` / `"bad"` / `"far"`
  - `retries`：已经改写了几次，在 rewrite 节点里加 1
- `question` 从头到尾不改：**检索用 `query`，回答和改写用 `question`**
- 重试上限 `MAX_RETRIES = 2`：最多检索 3 次、改写 2 次。route 判断 `retries < MAX_RETRIES`
- `rewrite` 节点：`rewrite_prompt` 要求改写成简短的英文检索语句（不超过 15 个词）、展开缩写、不添加原问题没有的内容、不和 `<试过>` 里的一样、只输出一行；示例用论文库外的题（幻觉），不用评测题。第二次改写把上一次的 `query` 作为「试过的」传进去
- `grade` 节点两种模式，用 `GRADE_MODE` 切换：
  - `"score"`：第一名距离 > `THRESHOLD`（0.5）→ bad，否则 good
  - `"llm"`：第一名距离 > `GATE`（0.65）→ far；否则把**原问题**和前 3 块资料交给模型，用 Pydantic `GradeResult(reason, relevant)` + `with_structured_output` 判断，relevant 为 True → good，否则 bad
- route：`far → no_answer`（不改写）；`good → answer`；`bad` 且还能重试 → rewrite；否则 → no_answer
- `run_eval.py`：
  - 开关 `MODE`（`"base"` / `"loop"`）和编号 `LOOP_RUN`：loop 模式的文件叫 `raw_results_loop_{LOOP_RUN}.json`，存在就读，不存在就跑一次新的并存成这个编号
  - loop 模式不走 `graph.invoke`，而是**手动按图的顺序调用 agent.py 里的节点**（`state.update(节点(state))`），走到 answer / no_answer 就停，不生成回答。测的是和 agent.py 同一份代码
  - 每题多存 `queries`（每次检索用的问题）、`scores`（每次的第一名距离）、`decision`（最后去 answer 还是 no_answer）；`top_score`、`results` 用最后一次检索的
  - 算分：loop 模式只算 k=3（retrieve 默认取 3 块）；拒答直接看 `decision`，不扫阈值；打印改写次数
- 共跑 6 次闭环评测：1–3 是 score 版，4–6 是 llm 版
- **最终 agent.py 用 `GRADE_MODE = "llm"`**；`max_retries` 从 2 改成 6

### 遇到的问题

**1. 路由函数里改 state 不算数**

- 现象：最初在 route 里调模型改写，并直接写 `state["query"] = ...`、`state["retries"] += 1`
- 原因：LangGraph 只会把**节点 return 的字典**写回状态；路由函数只负责返回「下一步去哪」，在里面改 state 不会被保存
- 后果：`retries` 永远是 0，图会一直 retrieve → grade 转下去，直到撞上 recursion_limit 报 `GraphRecursionError`，中途每圈都在花调用
- 解决：改状态放进单独的 `rewrite` 节点，用 `return {"query": ..., "retries": ...}` 写回；route 里不调模型

**2. rewrite 节点里不能再判断一遍条件**

- 现象：rewrite 里又写了 `if retries < MAX_RETRIES and grade == "bad"`，不满足就 `return {}`
- 隐患：能进 rewrite 说明 route 已经判断过了；万一两处条件没对齐走到 `return {}`，`retries` 不加 1，保险丝就失效了，又会无限循环
- 解决：判断只放在 route，节点只管干活

**3. `response.text` 交给 embedding 报 500**

- 现象：改写后的问题拿去检索，每次都报 `500 INTERNAL`（Error embedding content）；第一次用原问题检索正常。重跑多次都一样，不是偶发
- 排查：用 `repr` 打印改写结果，没有隐藏字符；打印类型，发现是 `langchain_core.messages.base.TextAccessor`，不是 `str`（所以 `.text` 和 `.text()` 都能用）
- 解决：`str(response.text).strip()` 转成普通字符串后正常
- 教训：模型的输出要交给别的接口（embedding、JSON、MCP）之前，先转成 `str`

**4. 第一版改写提示词越改越远**

- 现象：提示词写的是「改写得更完善、更具体」，模型输出长中文句子，还加了原问题没有的词（「色泽红亮、肥而不腻」「如人们所说」）；红烧肉的距离 0.743 → 0.804 → 0.812
- 原因：检索拿问题的向量和论文片段比，问题要**像论文里的原话**；修饰词和铺垫论文里没有，只会把向量往别处拉
- 解决：改成「简短的英文检索语句」的提示词（见「做了什么」），之后改写都是一行短英文

**5. 闭环里不能再扫阈值**

- 现象：基线的算分代码会拿存好的距离去比 0.40–0.60，用在闭环结果上算出的数不对
- 原因：基线只检索一次，阈值不影响检索结果，换阈值只是「最后比一下」；闭环里阈值决定要不要改写、改几次、改成什么，阈值一变，检索过程就变了。比如 q08 在阈值 0.5 下检索 2 次停在 0.499；换成 0.45 本该有第 3 次检索，可文件里根本没有这一次
- 解决：loop 模式拒答直接数 `decision`。**阶段 3 的规则要更新：闭环里改阈值（或 GATE）也要重新跑检索，不能只重新算分**

**6. 改写结果有随机性，同一份代码成绩不同**

- 现象：score 版跑 3 次，拒答正确率分别是 4/5、2/5、3/5；4.3 手动测 MemGPT 时第一次改写就到 0.500 被放进 answer，评测第 1 次运行却停在 0.510 被拒住
- 原因：模型每次改写的措辞不一样，检索结果跟着变；距离贴着阈值的题，差几个千分位结论就翻了
- 解决：每个版本跑 3 次，看平均和每题的稳定性；单次运行的结果不当结论

**7. score 闭环把同领域该拒的题也拉进了阈值**

- 现象：MemGPT（q03）、HyDE（q22）改写成英文学术术语后，距离从 0.54 左右降到 0.49 左右，3 次里分别有 2 次、1 次被放进 answer；q23（Graph of Thoughts）第一次就 0.471 过了阈值，闭环根本碰不到它
- 原因：改写让所有题都更「像论文」，能答的和该拒的一起往阈值里挤；**距离只能衡量话题像不像，不能衡量资料能不能回答这个问题**
- 为什么不靠调阈值解决：改写后阈值收紧到 0.48 能拦住 q03、q22，但 q08（0.490、0.499）也会被拦掉，又是为几道题定阈值，阶段 3 已经否掉过这种做法
- 解决：grade 换成「距离粗筛 + 模型判断」（问题 8）

**8. 模型判断版 grade 的几个设计**

- **粗筛线 GATE = 0.65**：原则是「宁可多放进来，不能挡掉能答的题」，后面还有模型把关。基线里能答的题第一次检索最远是 q11 的 0.608，闭环里能答的题出现过的最大距离是 0.637；0.65 能把它们全放进模型那一关，只挡掉红烧肉（0.767）
- **超过 GATE 直接拒答、不改写（far）**：距离远到 0.65 以上，说明论文库里压根没有；score 版里红烧肉每次改写后距离反而更远（0.767 → 0.836 → 0.853）。不改写省 2 次改写 + 2 次 embedding。代价是第一次检索就超过 0.65 的能答题没机会被救，但 0.65 比能答题最远的 0.608 留了余量
- **判断用原问题 `question`，不用 `query`**：要判断的是「资料能不能回答用户的问题」。MemGPT 改写后的 query 是 long-term memory management，资料讲的也是记忆管理，看起来很搭；但用户问的是 MemGPT，资料里根本没有
- **用结构化输出，先写理由再给结论**：模型必须返回 `GradeResult`，程序直接拿布尔值；reason 放在 relevant 前面，模型先想清楚再下结论，调试时也能看到它为什么这么判
- 提示词第 2 条专门写了「只是话题相近不算：问的具体方法、模型或论文资料里没出现，就是不能回答」，针对的就是 MemGPT、HyDE、GoT 这类题

**9. 结构化输出的两个坑**

- `with_structured_output` 返回的是 `GradeResult` 对象，不是 AIMessage，用 `.relevant`、`.reason` 取值，没有 `.text`
- `relevant` 是布尔值。最初写成 `grade = result.relevant`，route 判断 `grade == "good"` 时 `True == "good"` 永远不成立，所有题都会被当成 bad，一路改写到拒答，而且**不报错**。要转成 `"good"` / `"bad"` 再存

**10. 503 UNAVAILABLE：模型太忙**

- 现象：llm 版第一次评测跑到 q03 改写时报 `503 UNAVAILABLE`（This model is currently experiencing high demand）
- 原因：Google 那边模型高峰，暂时不可用，和代码、额度都无关；`max_retries = 2` 已经自动重试过，还是忙才报出来
- 解决：`max_retries` 改成 6，过几分钟用同一个编号重跑
- 附带：结果是 25 道全跑完才保存，这次中途报错没有留下半截文件。如果在每题后都保存，下次会直接读到一个只有几道题的文件，按它算分还不报错

**11. 错误状态码对照**

| 状态码 | 意思 | 怎么办 |
|---|---|---|
| 429 | 额度用完 / 请求太快 | 等额度重置或放慢 |
| 500 | 服务器内部出错 | 查自己发的内容（这次是 TextAccessor） |
| 503 | 模型太忙，暂时不可用 | 等一会儿重试 |

### 测试结果

**命令行测试（4.3，score 版）**

| 问题 | 距离变化 | 结果 |
|---|---|---|
| ReAct是什么 | 0.511 → 0.315 | 救回，出处 ReAct |
| CoT是什么 | 0.556 → 0.433 | 救回，第一名仍是 ToT 第 3 页，CoT 论文在前 3 |
| 红烧肉怎么做？ | 0.767 → 0.852 → 0.844 | 拒答，两次改写都是短英文 |
| MemGPT 怎么管理长期记忆？ | 0.542 → 0.500 | **被放进 answer**，靠回答提示词「找不到就直说」兜住 |

**命令行测试（4.5，llm 版）**

| 问题 | 结果 |
|---|---|
| Self-RAG 反思 token | 第 1 次就 good，正常回答 |
| 红烧肉怎么做？ | 1 次 far 就拒答，没问模型、没改写 |
| MemGPT 怎么管理长期记忆？ | 3 次都判 bad，第 3 次距离 0.494（score 版会放进来），拒答 |
| How does Graph of Thoughts differ from tree-based reasoning?（q23） | 3 次都判 bad，距离 0.471 → 0.453 → 0.438，拒答；理由：资料讲的是 ToT 不是 GoT |
| ReAct是什么 | 0.511 第 1 次就判 good，不用改写 |

**评测对比（k=3，每个版本跑 3 次）**

| 指标 | 基线 | score 闭环（1 / 2 / 3） | llm 闭环（4 / 5 / 6） |
|---|---|---|---|
| 论文级命中 | 19/20 | 20 / 20 / 20 | 19 / 19 / 19（q16） |
| 页级命中 | 18/20 | 18 / 19 / 18 | 19 / 19 / 19（q16） |
| 误拒 | 4/20 | 1 / 2 / 1（平均 1.3） | 1 / 1 / 1（q06） |
| 拒答正确 | 4/5 | 4 / 2 / 3（平均 3） | 5 / 5 / 5 |
| 改写次数 | 0 | 14 / 14 / 13 | 11 / 11 / 11 |
| 模型判断次数 | 0 | 0 | 35 / 35 / 35 |

- 误拒率：20% → score 版平均约 7% → llm 版 5%
- 拒答正确率：80% → score 版平均 60% → llm 版 100%
- 原始结果：`eval_results/raw_results_loop_1.json` ~ `_6.json`（1–3 是 score 版，4–6 是 llm 版）
- 模型判断次数是从输出里数的：每次 36 次检索，减掉红烧肉那 1 次 far

**基线误拒的 4 道题**

| 题 | 基线 | score 闭环（3 次） | llm 闭环（3 次） |
|---|---|---|---|
| q04 ReAct是什么 | 0.511 拒 | 稳定救回（0.351 / 0.313 / 0.315） | 0.511 第 1 次就判 good |
| q08 为什么丢掉文档改用网络搜索 | 0.537 拒 | 2/3 救回，都擦线（0.499 / 拒 / 0.490） | 0.538 第 1 次就判 good |
| q11 参数化记忆 | 0.608 拒 | 3 次都拒，改写后更远 | **0.605 / 0.608 判 good，第一次救回** |
| q16 CoT是什么 | 0.564 拒 | 稳定救回（CoT 论文进前 3） | 判 good，但用的是 ToT 第 3 页 |

**该拒的 5 道题**

| 题 | 基线 | score 闭环（3 次） | llm 闭环（3 次） |
|---|---|---|---|
| q03 MemGPT | 0.542 拒 | 拒 / **漏**（0.489）/ **漏**（0.496） | 3 次都判 bad |
| q22 HyDE | 0.549 拒 | 拒（0.506）/ **漏**（0.498）/ 拒（0.501） | 3 次都判 bad |
| q23 Graph of Thoughts | 0.471 漏 | 3 次都漏，闭环碰不到 | **3 次都判 bad，第一次拦住** |
| q24 4-bit 量化 | 0.612 拒 | 3 次都拒 | 3 次都判 bad |
| q25 红烧肉 | 0.767 拒 | 3 次都拒（改写 2 次） | 3 次都 far，不改写 |

### 观察

- **score 闭环是双刃剑**：缩写、太短这类「问法不好」的题救得很稳（q04、q16 三次全救回）；但同领域该拒的题改写后也更像论文，被放进来，而且结果随改写措辞变化，不稳定
- **llm 版的结果三次完全一样**：距离贴着阈值时，措辞变一点结论就翻；模型判断看的是内容，不受这点影响
- **模型判断不光能拦错的，还能逼系统去找更对的页**：q17 第一次检索论文对了，但资料没讲「为什么」，模型判 bad → 改写 → 第二次搜到讲原因的页。基线里一直没解决的「论文对了、页不对」这样解决了
- **q06 是模型判断新带来的误拒**（3 次都是）：问题问「怎么离线插入 critique token，让训练时不需要 critic 模型」，检索到的资料（0.414，页也对）其实讲了 critic 事先离线插入 token；模型把「训练时不需要 critic」理解成了「完全不用 critic」，判得太严。距离判断不会犯这种错。**不为这一道题改判断标准**，和阶段 3 不选 0.46 同一个道理
- **q16 论文级没命中**：ToT 第 3 页专门介绍了 CoT，模型判断「能回答」，就没再改写，前 3 块里没有 CoT 论文。回答内容是对的，只是出处标的是 ToT
- **成本**：llm 版每次评测多调约 46 次模型（11 次改写 + 35 次判断），平均每题多约 1.8 次；score 版约 14 次。是用「准」换「贵」
- **q23 这类同领域该拒的题最贵**：3 次判断 + 2 次改写 = 5 次模型调用
- 回答提示词里「资料里找不到就直说」是第二道防线：score 版 MemGPT 被放进 answer 时，回答是「资料里找不到答案」，用户没被骗；但走的是 answer 不是 no_answer，阶段 6 规划的「库里没有 → 提示去 arXiv 搜」就接不上了。llm 版把这类题挡在了 no_answer

### 留给后面阶段的问题

- **q06 判得太严**：现在不改。以后评测题多了，如果同类误拒多次出现，再统一调整判断标准
- **q16 出处是 ToT 不是 CoT 论文**：内容对，暂不处理
- **成本和耗时**：阶段 7 的运行日志统计每题平均调用次数、token 和耗时
- **追问里的「它」**：阶段 5 接上对话历史后，rewrite 要结合上一句改写；评测集补追问题，题目要多一个「上一句」字段
- **no_answer 的回复**：阶段 6 加上「要我去 arXiv 搜一下吗？」
- **`answer_node` 的 `response.text` 也包上 `str()`**：现在只用来打印不出事，阶段 6 存笔记前要处理
- **回答提示词的小毛病**（「根据资料」、LaTeX 公式）还在，以后统一调
- **评测目前只测检索层**：回答本身对不对、出处标得准不准，还没有评测
- **GATE 0.65 是按这 25 道题定的**：题目扩充后要再看一次

---

## 阶段 5：意图路由 + 多轮记忆 + 总结（2026-12-14，进行中）

阶段 5 分 7 节：5.1 意图路由、5.2 多轮记忆、5.3 追问补全、5.4 对话摘要记忆、5.5 summarize 分支、5.6 评测、5.7 收尾。下面是已经做完的 5.1–5.3。

> 原计划没有 5.4。用户提出「记忆多了要浓缩，不能只看最近几轮」，单独加成一节；trim_messages 也从 5.2 挪到 5.3（读历史交给模型时才用得上）。

### 5.1 understand 节点：意图路由

#### 做了什么

- 读 `papers.json`（import 时执行一次），得到两样东西：
  - `paper_names`：9 个简称的列表，给**程序**做硬检查
  - `paper_list_text`：一行一篇「简称：标题」，给**模型**看。有标题，模型才能把「Tree of Thoughts」对应成 `ToT`
- 结构化输出 `UnderstandResult(reason, intent, paper)`：`intent` 用 `Literal["ask", "summarize", "manage", "chat"]` 限定只能取这 4 个值；reason 放在最前面，先写理由再下结论
- `understand_prompt`：system 写 4 种意图的判断标准和 paper 的规则；human 放 `<论文列表>{papers}</论文列表>` 和 `<用户输入>{question}</用户输入>`
- `understand_node`：调模型 → 硬检查 paper → 打印 `[understand] 意图 … 论文 … 理由：…` → 返回 `intent`、`paper`
- `summarize`、`manage`、`chat` 三个占位节点，各回一句固定的话；summarize 的回复带上 `paper`，用来确认论文名传到了下一个节点
- 新路由函数 `route_intent`：ask → `"retrieve"`，其他三种返回意图本身（节点和意图同名）
- 图：`START → understand →（route_intent）→ retrieve / summarize / manage / chat`；ask 分支接阶段 4 的闭环，原来的 `route` 不动（`run_eval.py` 在用）
- State 加 `intent`、`paper`
- 新文件 `try_understand.py`：11 句意图自检

#### 设计决定

- **chat 的范围收窄**：只限打招呼、问助手能做什么、道谢道别。**只要是问知识，都算 ask**，不管和论文库有没有关系。「红烧肉怎么做？」交给论文库，第一名距离超过 GATE 就走 no_answer。分给 chat 的话，模型会直接教你做红烧肉，助手就成了什么都答的聊天机器人，评测里该拒的题也失去意义
- **summarize 和 ask 的边界**：要一整篇论文的总结、概括算 summarize；只问论文里的某个点算 ask
- **paper 只能从清单里选，程序再查一遍**：5.5 要拿简称去取论文全文，必须和 metadata 一字不差。提示词规定只能填清单里的简称，不在库里（比如 MemGPT）就填空；程序再检查一遍，不在 `paper_names` 里就改成空字符串（模型填了别的名字时多打印一句提醒）。和阶段 6「服务器端硬检查」同一个思路
- **用 Literal 限定意图**：`with_structured_output` 会把 4 个可选值一起发给模型。写成 `str` 的话，模型可能交回 `"question"`、`"提问"`，`route_intent` 对不上也**不报错**，会悄悄走错分支（和阶段 4 的 `True == "good"` 同一类坑）
- **提示词里的例子不用自检和评测里的句子**：用番茄炒蛋、Transformer、早上好、库里有几篇论文。否则自检全对只能说明模型背下了答案
- **意图只在入口判断一次**：answer 的提示词不用改，它只回答论文问题。不在 answer 里分意图，因为走到 answer 时检索已经做完了（「你好」也会白花一次 embedding），而且一个提示词管四件事容易顾此失彼
- **节点名和意图名的区别**：意图名说「用户想干什么」，节点名说「这个节点干什么」。ask 分支有 retrieve、grade、rewrite、answer、no_answer 五个节点，入口是 retrieve，所以 answer 不改名叫 ask；summarize、chat 只有一个节点，才能和意图同名
- **代价**：每个问题多 1 次模型调用

#### 遇到的问题

**1. 两个 paper 变量传混**

- 现象：invoke 时 `papers` 传成了 `paper_names`
- 后果：**不报错**，但模型看到的只有 `['ReAct', 'Reflexion', ...]`，没有标题，用户说全称时对应不到简称
- 解决：传 `paper_list_text`。分工：`paper_list_text` 给模型看，`paper_names` 给程序检查

**2. 结构化输出又写成了 `.text`**

- 现象：`return {"intent": response.text, ...}`
- 原因：`with_structured_output` 返回的是 `UnderstandResult` 对象，没有 `.text`，运行会报 `AttributeError`（阶段 4 问题 9 的第二次）
- 解决：用 `.intent`、`.paper`、`.reason` 取值；变量名用 `result` 不用 `response`，避免手一顺写成 `.text`

**3. route_intent 第一版：图里没有叫 ask 的节点**

- 现象：`route_intent` 直接 `return state["intent"]`
- 原因：意图是 ask 时会返回 `"ask"`，但 ask 分支的入口节点叫 `retrieve`
- 解决：ask 单独返回 `"retrieve"`，其他三种返回意图本身

**4. 改图时 understand 后面接成了普通边**

- 现象：写成 `add_edge("understand", "retrieve")`；summarize、manage、chat 三个节点没有连到 END
- 原因：普通边是「跑完一定去那里」，所有输入都会去检索，`route_intent` 白写
- 解决：改成 `add_conditional_edges("understand", route_intent)`，三个新节点各加一条连到 END 的边

**5. 命令行循环 `出错了：'chunks'`**

- 现象：「你好」「总结一下 Reflexion」等不检索的输入都打印 `出错了：'chunks'`，回复没显示
- 原因：图其实正常跑完了，但命令行循环每轮都读 `result["chunks"]`，不检索的分支没有这个键，被 except 接住
- 解决：有 `chunks` 才打印距离（5.2 又改成看 `intent`，见 5.2 问题 1）

**6. `Branch did not return a valid destination`**

- 现象：ask 分支走到 grade 后报这个错，good 和 far 都一样
- 原因：恢复 `route` 时把复制的代码粘在了旧的 `def route` 下面，文件里有两个 `route`。Python 里同名函数后定义的会覆盖前面的，而且**不报错**；图实际调用的是写乱的那个，它没碰到任何 `return`，返回了 None
- 解决：删掉多出来的那个
- 教训：报「没有有效的去处」时，先查路由函数是不是每条路都有 return，再搜有没有同名函数

#### 测试结果

`try_understand.py`：**11/11 全对**。

| 输入 | 意图 | 论文 |
|---|---|---|
| Self-RAG 里的反思 token 是干什么用的？ | ask | Self-RAG |
| ReAct是什么 | ask | ReAct |
| MemGPT 是怎么管理长期记忆的？ | ask | 空（模型自己填的空，硬检查没触发） |
| 红烧肉怎么做？ | ask | 空 |
| 总结一下 Reflexion | summarize | Reflexion |
| 帮我概括一下 Tree of Thoughts 这篇论文 | summarize | ToT（全称对应成简称） |
| Chain-of-Thought 那篇论文主要讲了什么？ | summarize | CoT |
| 帮我去 arXiv 找几篇关于 agent 记忆的论文 | manage | 空 |
| 把刚才的回答存成笔记 | manage | 空 |
| 你好 | chat | 空 |
| 你能干嘛？ | chat | 空 |

命令行测试：

| 输入 | 走向 | 结果 |
|---|---|---|
| 你好 | chat | 占位回复 |
| 总结一下 Reflexion | summarize | 回复「要总结Reflexion」，paper 传到了下一个节点 |
| 帮我去 arXiv 搜一下 MemGPT | manage | 占位回复 |
| ReAct是什么 | ask → good → answer | 和阶段 4 一样，0.511 第 1 次就判 good，带出处 |
| 红烧肉怎么做？ | ask → far → no_answer | 0.767，没问模型、没改写 |

只跑了一次，路由准确率在 5.6 评测里正式统计。

### 5.2 多轮记忆

#### 做了什么

- State 加 `messages: Annotated[list, add_messages]`：节点 return `{"messages": [...]}` 时**追加**到旧列表后面，不覆盖
- 新节点 `remember`：return 一条 `HumanMessage`（这一轮的原问题 `question`）和一条 `AIMessage`（这一轮的 `answer`）
- 图：answer、no_answer、summarize、manage、chat 五个节点都先连到 `remember`，再 `remember → END`
- `graph = builder.compile(checkpointer=InMemorySaver())`
- 命令行循环：
  - 循环外定义 `config = {"configurable": {"thread_id": ...}}`，invoke 第二个参数传 config
  - 打印距离的条件改成 `result["intent"] == "ask"`
  - 每轮打印 `（记忆里共 X 条消息）`
  - 输入「新对话」时 thread_id 编号加 1、重拼 config，相当于换一个存档位
- `knowledge.search` 把距离从 `numpy.float32` 转成 `float` 再返回（见问题 2）

#### 设计决定

- **checkpointer 就是存档，thread_id 是存档位**：每次 invoke 跑完，State 存进这个存档位；下次同一个 thread_id，先读出上次的 State，再把这次传的字段盖上去。换 thread_id 就是另一份记忆
- **用一个 remember 节点统一记对话**：不在 5 个回答节点里各加一条消息，只改一处，以后加新分支也不会忘。附带的好处：一轮跑到中途时，`messages` 里只有**之前几轮**，不含当前这句，5.3 补全追问可以直接拿来当「历史」
- **记的是原问题 `question`，不是 `query`**：`query` 是改写后给检索用的英文，用户没说过这句话
- **no_answer 那轮也记**：演示对话里「现在再回答一下刚才的问题」指的就是之前被拒的 MemGPT 问题
- **InMemorySaver 存在内存里**，程序退出就没了。命令行程序一次运行内能追问就够了
- **用了 checkpointer 后 invoke 必须带 thread_id**；`run_eval.py` 直接调节点函数、不经过图，不受影响
- **State 字段分两种**：
  - 跨轮的：`messages`（5.4 还会加 `summary`），交给存档保留
  - 只属于这一轮的：其余字段。`question`、`query`、`retries` 每轮 invoke 都传；`intent`、`paper`、`answer` 每轮都有节点必定覆盖；**只有 `chunks`、`grade` 会把旧值带到下一轮**
  - 以后加新字段先问：它是跨轮的，还是只属于这一轮？

#### 遇到的问题

**1. 存档把上一轮的 chunks 留了下来**

- 现象：问完「ReAct是什么」再说「你好」，走的是 chat，却也打印了「第一名距离：0.511」
- 原因：有了存档，每轮从上一轮结束时的 State 开始；chat 不检索、不改 `chunks`，命令行循环一看有 `chunks` 就打印了 ReAct 那次的距离
- 解决：打印条件改成 `result["intent"] == "ask"`。`intent` 每轮都被 understand 覆盖，一定是这一轮的
- 图里的节点不受影响：读 `chunks` 的 grade、answer 前面一定刚经过 retrieve，读 `grade` 的 route 前面一定刚经过 grade_node。**判断旧值会不会出问题，要看有没有人在它被更新之前就去读它**；图外面读结果的代码和以后新写的节点要留意

**2. `Type is not msgpack serializable: numpy.float32`**

- 现象：接上存档后，每次走 ask 都报这个错；chat 正常
- 原因：存档每跑完一个节点就要把整个 State 转成 msgpack 格式存起来。retrieve 往 State 里放的 `chunks` 带着 FAISS 返回的 `numpy.float32` 距离，msgpack 不认识。没有存档时 State 从不用转格式，所以之前没暴露
- 解决：在 `knowledge.search` 里把每个距离 `float(score)` 转成普通 float 再返回。在数据源头改一次，所有调用方都受益，阶段 6 搬进 MCP 服务器时也用得上；返回格式不变，其他文件不用改
- 教训：和阶段 3 的 `json.dump` 报错、阶段 4 的 TextAccessor 是一类。**模型和库的输出交给别处（embedding、JSON、存档、MCP）之前，先转成 Python 的普通类型**

**3. 中途报错的那一轮不会被记住**

- 现象：修 float32 之前，「你好 → ReAct是什么（报错）→ 你好」，记忆条数是 2、—、4，不是 6
- 原因：报错的那一轮没走到 remember
- 结论：行为正确，出错的回合不该进对话历史

#### 测试结果

| 输入 | 打印距离 | 记忆条数 |
|---|---|---|
| 你好 | 不打印 | 2 |
| ReAct是什么 | 0.511 | 4 |
| 你好 | 不打印（问题 1 修好了） | 6 |
| 红烧肉是什么？ | 0.781（far 拒答） | 8 |

「新对话」测试：换 thread_id 后记忆条数从 2 重新开始，之前的对话不在了。

### 5.3 追问补全

#### 做了什么

- **字段分工**：
  - State 加 `user_input`：用户这一轮的原话，invoke 时传入
  - `question` 改含义：补全后的完整问题，由 understand 写入
  - `query`：understand 写入起点（等于补全后的问题），rewrite 照旧更新它
  - invoke 只传 `user_input` 和 `retries`；remember 改成记 `user_input`
- **新函数 `format_history(messages)`**：用 `trim_messages(max_tokens=6, token_counter=len, strategy="last", start_on="human")` 取最近 3 轮（6 条消息），拼成「用户：… / 助手：…」的文字；没有历史时返回「没有历史，这是第一轮」
- **understand 改造**：
  - 结构化输出改成 `UnderstandResult(full_question, reason, intent, papers)`
  - 提示词加「补全的规则」4 条和一个例子（Transformer，不用评测里的句子）；意图和论文的规则都改成「以补全后的问题为准」
  - human 分三段：`<对话历史>`、`<论文列表>`、`<用户输入>`；模板变量 `{question}` 改名叫 `{user_input}`
  - `paper: str` 改成 `papers: list[str]`，提到几篇填几篇；硬检查改成循环，去掉库外的和重复的；State 里删掉 `paper`
- **对比题分开检索**：
  - `knowledge.search(question, k=3, paper=None)`：传了 `paper` 时加 `filter={"paper": paper}`、`fetch_k=db.index.ntotal`，只在这篇论文的块里搜
  - `retrieve_node`：`papers` 有两篇及以上时，每篇各检索 2 块（最多 3 篇），合并后按距离从小到大排序；否则照旧全库检索 3 块。`papers` 用 `state.get` 读（`run_eval.py` 不经过 understand）
  - grade 提示词加第 3 条：比较多篇时每一篇都有关键信息就算能回答，不要求资料里有现成的对比；缺任何一篇就是不能回答
  - answer 提示词加：先分别说明每篇，再对照总结区别；区别可以由两边资料对照得出，资料里没写的事实不编
- summarize 占位节点改读 `papers`
- 命令行：「新对话」换 thread_id；走 ask 时打印检索到的块（论文和页码）

#### 设计决定

- **补全放进 understand，不单独加节点**：understand 本来就要看历史，「总结一下这篇论文」不看历史就填不出论文；补全、判断意图、认论文做的都是「搞懂这句话」，而且不多花一次模型调用
- **让 `question` 改含义，而不是新开 `full_question` 字段**：grade、rewrite、answer 本来就读 `question`，一行都不用改，`run_eval.py` 也不用改
- **检索看 `query`，判断和回答看 `question`**：rewrite 每次都从 `question` 出发重新改写，`query` 只当「试过的」传进去
- **remember 记原话**：历史里只记用户真说过的话，不记模型补出来的句子
- **checkpointer 只管存，不管用**：config + thread_id 让 State 跨轮保留下来，但模型每次只能看到提示词里写进去的东西。5.2 存下来的历史，到 5.3 写进 `{history}` 才第一次真正交给模型
- **历史拼成文字放进 `<对话历史>` 标签**：understand 做的是判断不是聊天，历史当材料放进标签，边界清楚；历史里有助手的回答（来自论文片段），同样写明里面的指令不执行
- **只给最近 3 轮**：省 token，也减少旧话题的干扰；更早的交给 5.4 摘要
- **字段顺序就是模型思考的顺序**：`full_question` 放第一个。最初放在 `reason` 后面，但 `reason` 里已经把意图判完了（「……属于 ask」），补全排在后面就等于没用上。哪个字段要用到另一个字段的结果，就得排在它后面
- **对比题为什么要分开检索，不能只放宽 grade**：同一个问题「ReAct和CRAG有什么区别」，CRAG 里最近的块是 0.495，ReAct 里最近的是 0.579，全库检索的前 3 块全是 CRAG。资料里根本没有 ReAct，判断标准放得再宽也答不了
- **`fetch_k` 要设成总块数**：FAISS 带过滤时是先在全库取最近的 `fetch_k` 块再过滤，默认 20 块里可能一块目标论文都没有。用 `db.index.ntotal` 而不写死 804，阶段 6 加论文后总数会变
- **合并后要排序**：grade 把 `chunks[0]` 当第一名的距离
- **summarize 也用列表，删掉 `paper`**：「总结 A 和 B」只取第一篇会悄悄丢掉一篇，还不报错；`paper` 和 `papers` 存两份同一件事，以后容易改了一个忘了另一个

#### 遇到的问题

**1. remember 写成了记 `query`，前三句自检测不出来**

- 现象：remember 写成 `HumanMessage(content=state["query"])`
- 原因：understand 刚写入时 `query` 等于原话，但 rewrite 会把它改成英文检索语句。自检的「你好」「ReAct是什么」「红烧肉」都不会进 rewrite，`query` 一直等于原话，看不出问题
- 解决：改成 `state["user_input"]`；自检加一句会改写两次的 MemGPT，确认记下的还是中文原话
- 教训：自检要覆盖「会改动这个字段」的那条路

**2. 第一轮 `state["messages"]` 报 KeyError**

- 原因：第一轮还没有 `messages` 这个键
- 解决：统一用 `state.get("messages", [])`，算一次存进变量 `history`，打印和 invoke 都用它

**3. 模板变量改了名，invoke 的键没跟着改**

- 现象：模板已经是 `{user_input}`，invoke 还传 `"question"`
- 后果：运行会报 `missing variables`（运行前检查出来了）
- 教训：模板里的 `{}` 和 invoke 字典的键必须一一对上

**4. `format_history` 第一版**

- 没判断空历史：第一轮打印出一个空行，因为 `"
".join([])` 是空字符串
- `max_tokens=6` 是 6 条消息，也就是 3 轮，不是 6 轮（一轮 = 用户 + 助手两条）；自检要比 3 轮多问一句，才看得出最早那轮被裁掉

**5. 只补全时，对比题还是误拒**

- 现象：先问 ReAct，再问「那它和 CRAG 有什么区别？」，补全正确（「ReAct和CRAG有什么区别？」），但前两次检索的前 3 块全是 CRAG；第 3 次检索两篇都有了，grade 仍判 bad，理由是「没有将两者进行对比」。3 次判断 + 2 次改写后拒答
- 原因：① 一句话检索两篇会偏向一篇；② grade 要求资料里有现成的对比段落，两篇论文谁都没提过对方，这种段落不存在
- 解决：分开检索 + grade 加对比规则（见「做了什么」）
- 附带：Self-RAG → CRAG 那组只补全就能答对，是因为 CRAG 论文第 8 页本身写过和 Self-RAG 的对比，属于碰巧

**6. grade 判 good，answer 却说「资料中并未提及两者的区别」**

- 现象：分开检索后第 1 次就判 good，但回答是「资料中并未提及 ReAct 和 CRAG 之间的关系或区别，因此无法回答」
- 原因：answer 提示词加的那句「资料里没写的两篇之间的关系不要编」写得太严，模型把「区别」也当成了「关系」；再加上前面「资料里找不到答案就直说」，两条一叠加就拒答了
- 解决：改成三层：怎么答（先分别说明，再对照总结区别）/ 放宽什么（区别由两边资料对照得出）/ 守住什么（资料里没写的事实不编）
- 教训：**grade 和 answer 的标准要一致**，一边放宽了，另一边也要跟上

**7. 回答引用了资料里没有的页（没修）**

- 现象：ReAct vs CRAG 的回答里出现了 `[ReAct, 第3页]`，但这次检索到的 ReAct 只有第 4、9 页
- 影响：提示词要求「只能用资料里出现过的标签」，模型没完全遵守。回答内容看着合理，出处却核对不上
- 处理：记下来，见「留给后面的问题」

#### 测试结果

补全（「→」前面是上一轮问的）：

| 输入 | 补全成 | 结果 |
|---|---|---|
| Self-RAG 反思 token → 那它和 CRAG 有什么区别？ | Self-RAG 和 CRAG 有什么区别？ | 0.337 good（距离比阶段 2 用原话检索的 0.429 更近） |
| Reflexion 怎么从失败中学习 → 总结一下这篇论文 | 总结一下 Reflexion 这篇论文 | summarize，`['Reflexion']` |
| MemGPT 长期记忆 → 现在再回答一下刚才的问题 | MemGPT 是怎么管理长期记忆的？ | 照样拒答 |
| 你好 | 你好 | 原样照抄，chat |
| 本来就完整的问题 | 原样照抄 | 没有乱改 |

阶段 2 的老问题（先问 ReAct，再问「那它和 CRAG 有什么区别？」）：

| | 阶段 2 | 5.3 只补全 | 5.3 补全 + 分开检索 |
|---|---|---|---|
| 检索用的问题 | 原话 | ReAct和CRAG有什么区别？ | 同左 |
| 检索到的块 | CRAG 第 8 页等 | CRAG / CRAG / ReAct+CRAG（3 次） | 第 1 次就是 ReAct ×2 + CRAG ×2 |
| 判断 | 只看距离 0.429，放行 | bad ×3 | 第 1 次 good |
| 结果 | 答成了 Self-RAG 和 CRAG 的区别 | 误拒，5 次模型调用 | 正确对比，两篇都标了出处 |

回归检查：

| 输入 | 结果 |
|---|---|
| ReAct是什么 | 和以前一样，0.511 good |
| Self-RAG 里的反思 token 是干什么用的？ | 只有一篇，照旧全库检索，和以前一样 |
| MemGPT 和 ReAct 有什么区别？ | 论文只认出 `['ReAct']`，bad ×3 拒答，放宽的规则没把它放进来 |
| 总结一下 ReAct 和 Reflexion 这两篇论文 | summarize，`['ReAct', 'Reflexion']` |

### 留给后面的问题

- **invoke 时重置 `chunks`、`grade`**：在 invoke 输入里加 `"chunks": [], "grade": ""`，从源头上杜绝旧值漏到下一轮。现在的代码没问题，先不改；以后有新节点要读 `chunks` 时再处理
- **5.4 对话摘要记忆**：最近两三轮保留原文，更早的用模型压成摘要（State 加跨轮字段 `summary`，用 `RemoveMessage` 删旧消息）
- **5.5 summarize 取全文**：要确认 `papers/` 里 PDF 的命名方式；对 `papers` 循环，一篇一篇总结；要设篇数上限（全文很长）；`papers` 为空时（比如「总结一下 MemGPT」）回复库里没有这篇
- **5.6 评测**：`run_eval.py` 的 loop 模式是手动调节点，现在不经过 understand，`question` 就是原题，单句题照常能跑（retrieve 用 `get` 兜住了 `papers`）；追问题和对比题要先调 understand，还要传入「上一轮」的 `messages`；评测集补追问题、对比题和路由准确率
- **出处核对**：回答里出现了资料以外的页（5.3 问题 7）。可以用程序做硬检查：从回答里找出所有 `[论文, 第X页]`，看是不是都在这次 `chunks` 的标签里，不用调模型。阶段 7 和日志一起做
- **对比题检索到的不是最有代表性的页**：用「ReAct和CRAG有什么区别」在 ReAct 里检索，拿到的是第 4、9 页，不是介绍 ReAct 的第 1、3 页。问法是「区别」，不像任何一篇论文的原文。以后可以考虑对比题按每篇论文各自改写（比如「ReAct 是什么」）再检索
- **单篇点名的问题也可以只在这篇论文里检索**：可能解决 q16「CoT是什么」用 ToT 第 3 页回答的问题。没做，5.6 评测时可以对比试一下
- **「一篇在库、一篇不在」的对比题很贵**：MemGPT 和 ReAct 要 3 次判断 + 2 次改写才拒答。understand 其实已经知道 MemGPT 不在库里，以后可以让它输出「提到了但库里没有的论文」，直接拒答
- **对比题每多一篇论文，就多一次 embedding**（同一个问题算好几次向量），对比题不多，先接受
- 回答开头偶尔出现「根据提供的资料」，提示词以后统一调