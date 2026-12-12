import os                                                   # 用 os.getenv 读 .env 里的 Key
from dotenv import load_dotenv                              # 把 .env 文件读进环境变量
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # embedding 模型，把问题变成向量
from langchain_community.vectorstores import FAISS          # FAISS 向量库，用 load_local 读库


load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY"),
)

db = FAISS.load_local("index",embeddings,allow_dangerous_deserialization=True)
print(f"论文库已加载，共 {db.index.ntotal} 条")

def search(question,k=3):
    results = db.similarity_search_with_score(question,k=k)
    return results

if __name__ == "__main__":
    results = search("ReAct 是怎么把推理和行动结合起来的？")
    for doc, score in results:
        paper = doc.metadata["paper"]
        page = doc.metadata["page"]
        print(f"{score:.3f}  {paper} 第{page}页")