import os
import json
from langchain_core.documents import Document
import unicodedata
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import time

# 1.将所有pdf的每一页文字记录到all_docs列表中

# 将json文件转为字列表和字典
with open("papers.json","r",encoding="utf-8") as f:
    papers = json.load(f)
print(f"目前库中一共有{len(papers)}篇论文")


all_docs = []
# for循环九个字典，分别拿到路径并记录
for paper in papers:
    count = 0
    short = paper["short"]
    pdf_path = os.path.join("papers", f"{short}.pdf")
    reader = PdfReader(pdf_path)
    for i,p in enumerate(reader.pages,start=1):
        text = p.extract_text()
        # 统一把特殊字符换成普通字符
        text = unicodedata.normalize("NFKC", text)
        if text.strip() == "":
            continue
        doc = Document(page_content=text,metadata={"paper":short,"page":i})
        all_docs.append(doc)
        count += 1
    print(f"论文简称为{short}，总共{len(reader.pages)}页，实际{count}页")

print(f"共有{len(all_docs)}页文字")


# 2.将所有页数的文字进行切块

# 先建立切块器
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1300,
    chunk_overlap= 200
)

# chunks 为 document 对象的列表
# metadata 不变，从原来那页原样复制过来
# 只是 page_content 变短了，一页切成了好几段
chunks = splitter.split_documents(all_docs)

print(f"共切了all_docs为{len(chunks)}块")


# 将块转为向量放入向量库
load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY"),
)


# 保护：库已经存在就不重建，免得白花额度
if os.path.exists("index/index.faiss"):
    print("库已存在，如需重建请先删除 index 文件夹")
    exit()

batch_size = 50      # 每批 50 块
wait_seconds = 60    # 每批之后等 60 秒
db = None            # 还没有库

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]

    if db is None:
        # faiss库里存的每一条就是「向量 + Document」一对
        db = FAISS.from_documents(batch, embeddings)   # 第一批：新建库
    else:
        db.add_documents(batch)                         # 之后：往库里加

    print(f"已完成 {db.index.ntotal} / {len(chunks)}")
    time.sleep(wait_seconds)

# 把整个库存进项目里的 index 文件夹（没有会自动建）
db.save_local("index")
print("建库完成，库里一共", db.index.ntotal, "条向量")










