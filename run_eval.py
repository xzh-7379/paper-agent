import json        # 读题目文件、把结果写成 JSON 文件
import os          # os.path.exists 检查结果文件是否已存在；os.makedirs 建 eval_results 文件夹
import knowledge   # 用里面的 search() 检索；import 时会自动加载论文库

RAW_PATH = "eval_results/raw_results.json"

if os.path.exists(RAW_PATH):
    print(f"读取已有结果：{RAW_PATH}")
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        all_results = json.load(f)

else:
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
                            "paper": q["paper"],  # 从原题抄：正确的论文
                            "pages": q["pages"],  # 从原题抄：正确的页
                            "top_score": float(results[0][1]),  # 第一名的距离
                            "results": chunks,  # 整理好的小字典列表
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



for k in [3,5]:
    total = 0
    paper_hit = 0
    page_hit = 0
    paper_miss = []  # 论文没命中的题号
    page_miss = []  # 页没命中的题号
    for result in all_results:
        if not result["answerable"]:
            continue
        total += 1
        papers = [c["paper"] for c in result["results"][:k]]
        if result["paper"] in papers:
            paper_hit += 1
        else:
            paper_miss.append(result["id"])
        found = False
        for c in result["results"][:k]:
            if c["paper"] == result["paper"] and c["page"] in result["pages"]:
                found = True
                break
        if not found:
            page_miss.append(result["id"])
        else:
            page_hit += 1

    print(f"k={k}  论文级命中 {paper_hit}/{total}  没命中：{paper_miss}")
    print(f"k={k}  页级命中   {page_hit}/{total}  没命中：{page_miss}")


for t in [0.40, 0.45, 0.50, 0.55, 0.60]:
    answerable_total = 0  # 能答的题数
    reject_total = 0  # 该拒的题数
    wrong_reject = 0  # 误拒数
    right_reject = 0  # 正确拒答数
    wrong_reject_ids = []  # 误拒的题号
    for result in all_results:
        if result["answerable"]:
            answerable_total += 1
        else:
            reject_total += 1
        if result["top_score"]>t and result["answerable"]:
            wrong_reject += 1
            wrong_reject_ids.append(result["id"])
        if result["top_score"]>t and not result["answerable"]:
            right_reject += 1

    print(f"阈值 {t:.2f}  误拒 {wrong_reject}/{answerable_total}  拒答正确 {right_reject}/{reject_total}  误拒的题：{wrong_reject_ids}")






