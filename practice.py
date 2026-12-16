import agent

agent.summarize_paper = lambda paper: f"《{paper}》总结（假的）"   # 换成假的，不花调用

for papers in [[], ["ReAct"], ["ReAct", "ToT"], ["ReAct", "CoT", "ToT", "RAG"]]:
    print(f"\n===== {papers} =====")
    print(agent.summarize_node({"papers": papers})["answer"])