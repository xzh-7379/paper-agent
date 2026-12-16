import os                                                   # 用 os.getenv 读 .env 里的 Key
from dotenv import load_dotenv                              # 把 .env 文件读进环境变量
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # embedding 模型，把问题变成向量
from langchain_community.vectorstores import FAISS          # FAISS 向量库，用 load_local 读库
from pypdf import PdfReader
import unicodedata
import sys                      # 用 sys.stderr，打印到错误输出

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY"),
)

db = FAISS.load_local("index",embeddings,allow_dangerous_deserialization=True)
print(f"论文库已加载，共 {db.index.ntotal} 条",file = sys.stderr)

def search(question, k=3, paper=None):
    if paper is None:
        # 不指定论文：在全库里搜，和原来一样
        results = db.similarity_search_with_score(question, k=k)
    else:
        # 5.3：指定论文，只在这篇论文的块里搜（对比题分开检索用）
        results = db.similarity_search_with_score(
            question,
            k=k,
            filter={"paper": paper},     # 只留 metadata["paper"] 等于这个值的块
            fetch_k=db.index.ntotal,     # 先取出全部块再过滤；默认只取前 20 块，可能一块这篇论文的都没有，取出前20块再过滤
        )
    clean = []
    for doc, score in results:
        clean.append((doc, float(score)))   # numpy.float32 → 普通 float，存档、JSON 才认得
    return clean

def get_full_text(paper: str):
    pdf_path = os.path.join("papers", f"{paper}.pdf")
    reader = PdfReader(pdf_path)
    all_text = []                                  # 装每一页的文字
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()                 # 这一页的文字
        # 统一把特殊字符换成普通字符
        text = unicodedata.normalize("NFKC", text)
        if text.strip() == "":
            continue
        all_text.append(f"[第{i}页]\n{text}")
    return "\n\n".join(all_text)

if __name__ == "__main__":
    results = search("ReAct 是怎么把推理和行动结合起来的？")
    for doc, score in results:
        paper = doc.metadata["paper"]
        page = doc.metadata["page"]
        print(f"{score:.3f}  {paper} 第{page}页")