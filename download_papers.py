import json
import os
import time

import arxiv
import requests

# 1. 读论文清单
# Python 按 UTF-8 编码去读（r是读的方式打开文件）
with open("papers.json", "r", encoding="utf-8") as f:
    # 把文件里的 JSON 文字转成 Python 的列表和字典
    papers = json.load(f)
print(f"清单里共 {len(papers)} 篇论文")

# 2. 准备 papers/ 文件夹
# 后面True的意思是存在也没关系
os.makedirs("papers", exist_ok=True)

# 建一个arXiv客户端，负责往arXiv发请求
client = arxiv.Client()

# 3. 一篇一篇下载
for p in papers:
    short = p["short"]
    # 拼出pdf的路径，如ReAct的路径为 "papers/ReAct.pdf"
    pdf_path = os.path.join("papers", short + ".pdf")

    # 情况 1：已经下过就跳过，脚本断了可以直接重跑
    if os.path.exists(pdf_path):
        print(f"[跳过] {short} 已存在")
        continue

    # 情况 2：出错只影响这一篇，打印出来，接着下一篇
    try:
        # 3.1 按编号去 arXiv 查
        # 因为可以一下查多个，所以Search内部是列表的形式
        search = arxiv.Search(id_list=[p["arxiv_id"]])
        # 拿到查询的单子，即search后，客户端负责往arXiv发请求，并转为列表
        results = list(client.results(search))
        if len(results) == 0:
            print(f"[错误] {short}：arXiv 上找不到编号 {p['arxiv_id']}")
            continue
        # 一篇一篇查的，所以0就是列表里唯一的那一篇
        paper = results[0]

        # 情况 3：打印两个标题，人眼核对编号对不对
        arxiv_title = " ".join(paper.title.split())
        print(f"[核对] {short}")
        print(f"    清单标题：{p['title']}")
        print(f"    arXiv标题：{arxiv_title}")

        # 3.2 下载
        response = requests.get(paper.pdf_url, timeout=60)
        response.raise_for_status()

        # 情况 4：PDF 文件开头一定是 %PDF，不是的话不保存
        if not response.content.startswith(b"%PDF"):
            print(f"[错误] {short}：下到的不是 PDF，没有保存")
            continue

        # 3.3 保存
        with open(pdf_path, "wb") as f:
            f.write(response.content)
        print(f"[完成] {short}.pdf，{len(response.content) // 1024} KB")

    except Exception as e:
        print(f"[错误] {short}：{e}")

    # 情况 5：每篇之间等 3 秒，别请求太快
    time.sleep(3)

print("papers/ 里现在有：", sorted(os.listdir("papers")))