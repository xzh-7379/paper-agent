import json        # 读题目文件、把结果写成 JSON 文件
import os          # os.path.exists 检查结果文件是否已存在；os.makedirs 建 eval_results 文件夹
import knowledge   # 用里面的 search() 检索；import 时会自动加载论文库

RAW_PATH = "eval_results/raw_results.json"

# 保护：结果文件已经有了就不再检索，免得又花 25 次 embedding
if os.path.exists(RAW_PATH):
    print(f"{RAW_PATH} 已经存在，不重新检索。要重跑请先手动删掉这个文件。")
    exit()

os.makedirs("eval_results", exist_ok=True)

with open("eval_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

all_results = []
for q in questions:
    results = knowledge.search(q["question"], 5)

    # 改动 1：内层循环，把每个 (doc, score) 拆开，只留论文、页码、距离
    chunks = []
    for doc, score in results:
        chunks.append({
            "paper": doc.metadata["paper"],
            "page": doc.metadata["page"],
            "score": float(score),
        })

    all_results.append({"id": q["id"],
    "question": q["question"],
    "answerable": q["answerable"],
    "paper": q["paper"],          # 从原题抄：正确的论文
    "pages": q["pages"],       # 从原题抄：正确的页
    "top_score": float(results[0][1]),           # 第一名的距离
    "results": chunks,            # 整理好的小字典列表
    "lang": q["lang"],
    "named": q["named"],
    "evidence": q["evidence"],
    })

    # 改动 3：每道题打印一行进度
    print(f"{q['id']}  {float(results[0][1]):.3f}  {chunks[0]['paper']} 第{chunks[0]['page']}页")

# 改动 2：写到 RAW_PATH，和开头的保护检查的是同一个文件
with open(RAW_PATH, "w", encoding="utf-8") as f:
    f.write(json.dumps(all_results, indent=2, ensure_ascii=False))

print(f"已保存到 {RAW_PATH}，共 {len(all_results)} 道题")


