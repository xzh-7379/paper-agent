import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# load_dotenv()，建 embedding 对象（和建库时一模一样）
# 用 load_local 把 index 读回来
# 打印库里有几条向量
# 搜一个问题："ReAct 是什么？"，取前 3 块，带分数
# 循环结果，每一块打印一行：分数、论文简称、页码、内容前 100 个字

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001",
    api_key = os.getenv("GEMINI_API_KEY"),
)

# 这里读回的时候不需要embeddings，但是下面的检索是需要embeddings的
db = FAISS.load_local("index",embeddings,allow_dangerous_deserialization=True)
print(f"库里共有{db.index.ntotal}条向量")

questions = [
    "How does ReAct combine reasoning and acting?",
    "ReAct 是怎么把推理和行动结合起来的？",
    "What are reflection tokens used for in Self-RAG?",
    "Self-RAG 里的反思 token 是干什么用的？",
    "CRAG 的检索评估器是做什么的？",
    "MemGPT 是怎么管理长期记忆的？",
    "How do I bake sourdough bread?",
    "今天天气怎么样？"
]

scores = []

for q in questions:
    print("=" * 50)
    print(f"问题为：{q}")
    results = db.similarity_search_with_score(q,k=3)
    for doc,score in results:
        page = doc.metadata['page']
        paper = doc.metadata['paper']
        text = doc.page_content[:100].replace("\n", " ")
        print(f"{score:.3f}  {paper} 第{page}页  {text}")
    # similarity_search_with_score 返回的结果已经按距离从小到大排好了，第一个就是第一名，直接取：
    # 第一个document和score的一对，的第二个即score
    scores.append(results[0][1])

print("下列问题依次和第一名的距离为")
for i in range(0,len(questions)):
    print(f"{questions[i]}：{scores[i]:.3f}")



