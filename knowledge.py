import os                                                   # 用 os.getenv 读 .env 里的 Key
from dotenv import load_dotenv                              # 把 .env 文件读进环境变量
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # embedding 模型，把问题变成向量
from langchain_community.vectorstores import FAISS          # FAISS 向量库，用 load_local 读库
from pypdf import PdfReader
import unicodedata
import sys                      # 用 sys.stderr，打印到错误输出
from langchain_core.documents import Document      # 一页文字 + 它的论文名和页码
import time                                                          # 每批之间等一会儿
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 切块，阶段 1 用过

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY"),
)

db = FAISS.load_local("index",embeddings,allow_dangerous_deserialization=True)
print(f"论文库已加载，共 {db.index.ntotal} 条",file = sys.stderr)

BATCH_SIZE = 50        # 每批 50 块
WAIT_SECONDS = 60      # 两批之间等 60 秒（免费层每分钟 100 块）
splitter = RecursiveCharacterTextSplitter(chunk_size=1300, chunk_overlap=200)   # 和建库时一样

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

# 把一篇 PDF 读成一页一个 Document，和 build_index.py 里的做法一样
def read_pages(pdf_path, paper):
    docs = []
    reader = PdfReader(pdf_path)
    for i, page in enumerate(reader.pages, start=1):
        text = unicodedata.normalize("NFKC", page.extract_text())
        if text.strip() == "":
            continue
        docs.append(Document(page_content=text, metadata={"paper": paper, "page": i}))
    return docs

# 把一篇论文加进向量库，返回加了多少块。出错会抛异常，库不会变
def add_docs(docs):
    # 1. 切块，把文字和 metadata 分开放
    chunks = splitter.split_documents(docs)
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]

    # 2. 分批算向量，先放在 vectors 里
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        if i > 0:
            time.sleep(WAIT_SECONDS)                        # 第二批开始，先等 60 秒
        batch = texts[i:i + BATCH_SIZE]
        vectors.extend(embeddings.embed_documents(batch))   # ← 只算，不碰 db

    # 3. 全部算完了，一次存进去，再存到硬盘
    db.add_embeddings(list(zip(texts, vectors)), metadatas=metadatas)   # ← 循环外面才存
    db.save_local("index")
    return len(chunks)

if __name__ == "__main__":
    results = search("ReAct 是怎么把推理和行动结合起来的？")
    for doc, score in results:
        paper = doc.metadata["paper"]
        page = doc.metadata["page"]
        print(f"{score:.3f}  {paper} 第{page}页")