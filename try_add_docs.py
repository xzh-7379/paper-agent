import os
import shutil

# 在 test_library 里测，不碰真正的论文库
if not os.path.exists("test_library/papers/MemGPT.pdf"):
    print("先运行 python try_download.py，把 MemGPT 的 PDF 下载到 test_library")
    exit()
if os.path.exists("test_library/index"):
    shutil.rmtree("test_library/index")
shutil.copytree("backup_9papers/index", "test_library/index")
os.chdir("test_library")       # 换到临时论文库里，再加载 knowledge

import knowledge

passed = 0
total = 0

def check(name, ok):
    global passed, total
    total += 1
    if ok:
        passed += 1
        print(f"✅ {name}")
    else:
        print(f"❌ {name}")

# 从硬盘重新读一遍，看存了多少条
def count_on_disk():
    db = knowledge.FAISS.load_local("index", knowledge.embeddings, allow_dangerous_deserialization=True)
    return db.index.ntotal

# 假的 embedding：第 1 批正常，第 2 批报错，用来模拟额度用完。不花额度
class BrokenEmbeddings:
    count = 0
    def embed_documents(self, texts):
        self.count += 1
        if self.count >= 2:
            raise RuntimeError("429 模拟额度用完")
        return [[0.0] * 3072 for t in texts]

print("\n--- 算到第 2 批时出错 ---")
real_embeddings = knowledge.embeddings
real_wait = knowledge.WAIT_SECONDS
knowledge.embeddings = BrokenEmbeddings()
knowledge.WAIT_SECONDS = 0
docs = knowledge.read_pages("../backup_9papers/papers/ReAct.pdf", "Broken")
try:
    knowledge.add_docs(docs)
    check("错误抛出来了", False)
except RuntimeError as e:
    check(f"错误抛出来了：{e}", True)
check(f"库里一块都没多，还是 804 条（现在 {knowledge.db.index.ntotal}）", knowledge.db.index.ntotal == 804)
knowledge.embeddings = real_embeddings
knowledge.WAIT_SECONDS = real_wait

print("\n--- 正常加入 MemGPT（超过 50 块的话，中间会等 60 秒）---")
docs = knowledge.read_pages("papers/MemGPT.pdf", "MemGPT")
n = knowledge.add_docs(docs)
print(f"   {len(docs)} 页，切成 {n} 块")
check("返回了块数", isinstance(n, int) and n > 0)
check(f"库里变成 804 + {n} 条（现在 {knowledge.db.index.ntotal}）", knowledge.db.index.ntotal == 804 + n)
check("硬盘上也存好了", count_on_disk() == 804 + n)

print("\n--- 检索 MemGPT ---")
results = knowledge.search("MemGPT 是怎么管理长期记忆的？")
for doc, score in results:
    print(f"   {score:.3f}  {doc.metadata['paper']} 第{doc.metadata['page']}页  {doc.page_content[:40]!r}")
check("第一名是 MemGPT", results[0][0].metadata["paper"] == "MemGPT")

check("真正的论文库没有被动到",
      os.path.getsize("../index/index.faiss") == os.path.getsize("../backup_9papers/index/index.faiss"))
print(f"\n★ 通过 {passed}/{total}")