# 5.1 的意图自检：11 句话，看意图和论文认得对不对
from agent import understand_node

# （用户输入，应该的意图，应该的论文）
tests = [
    ("Self-RAG 里的反思 token 是干什么用的？", "ask", ["Self-RAG"]),
    ("ReAct是什么", "ask", ["ReAct"]),
    ("MemGPT 是怎么管理长期记忆的？", "ask", []),
    ("红烧肉怎么做？", "ask", []),
    ("总结一下 Reflexion", "summarize", ["Reflexion"]),
    ("帮我概括一下 Tree of Thoughts 这篇论文", "summarize", ["ToT"]),
    ("Chain-of-Thought 那篇论文主要讲了什么？", "summarize", ["CoT"]),
    ("帮我去 arXiv 找几篇关于 agent 记忆的论文", "manage", []),
    ("把刚才的回答存成笔记", "manage", []),
    ("你好", "chat", []),
    ("你能干嘛？", "chat", []),
]

right = 0
wrong = []
for text, intent, papers in tests:
    print(f"\n用户：{text}")
    result = understand_node({"user_input": text})
    if result["intent"] == intent and result["papers"] == papers:
        right += 1
    else:
        wrong.append(f"{text} → {result['intent']} {result['papers']}，应该是 {intent} {papers}")

print("\n===== 成绩 =====")
print(f"★ 意图自检：{right}/{len(tests)}")
for line in wrong:
    print("  错：", line)