import asyncio
import json
import os
import shutil
import sys
from mcp import Client, StdioServerParameters

TEST_DIR = "test_library"      # 临时论文库，每次运行都从备份重新复制一份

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

# 在 test_library 里启动服务器；env 用来换环境变量
def make_server(env=None):
    return StdioServerParameters(
        command=sys.executable,
        args=[os.path.abspath("library_server.py")],
        cwd=TEST_DIR,
        env=env,
    )

async def call(client, name, args):
    result = await client.call_tool(name, args)
    return result.content[0].text

def read_list():
    with open(f"{TEST_DIR}/papers.json", "r", encoding="utf-8") as f:
        return json.load(f)

async def main():
    if os.path.exists(TEST_DIR):
        shutil.rmtree(TEST_DIR)
    shutil.copytree("backup_9papers", TEST_DIR)
    pdf_path = f"{TEST_DIR}/papers/MemGPT.pdf"

    print("\n--- 1. embedding 失败（故意给一个错的 Key）---")
    async with Client(make_server({"GEMINI_API_KEY": "bad-key"})) as client:
        text = await call(client, "add_paper", {"arxiv_id": "2310.08560"})
        print("  ", text[:150])
        check("返回「错误：加进向量库失败」", text.startswith("错误：加进向量库失败"))
        check("下载的 PDF 删掉了", not os.path.exists(pdf_path))
        check("清单还是 9 篇", len(read_list()) == 9)

    async with Client(make_server()) as client:
        print("\n--- 2. 不该加的都要拒绝 ---")
        bad_list = [
            ("随便的文字", "abc"),
            ("编号后面夹带路径", "2310.08560/../../x"),
            ("已经在库里，带版本号", "2210.03629v3"),
            ("格式对但不存在", "2310.99999"),
        ]
        for name, arxiv_id in bad_list:
            text = await call(client, "add_paper", {"arxiv_id": arxiv_id})
            check(f"{name}：{text[:60]}", text.startswith("错误："))

        print("\n--- 3. 正常加入 MemGPT（中间会等 60 秒）---")
        text = await call(client, "add_paper", {"arxiv_id": "2310.08560"})
        print("  ", text[:200])
        check("返回「已下载并加入论文库」", text.startswith("已下载并加入论文库"))
        last = read_list()[-1]
        check("清单变成 10 篇，最后一篇三个键都对",
              len(read_list()) == 10 and set(last) == {"short", "title", "arxiv_id"}
              and last["short"] == "MemGPT" and last["arxiv_id"] == "2310.08560")

        print("\n--- 4. 不重启服务器，其他工具马上能用 ---")
        papers = json.loads(await call(client, "list_papers", {}))
        check("list_papers 列出了 MemGPT", "MemGPT" in [p["short"] for p in papers])
        text = await call(client, "search_papers", {"query": "MemGPT 是怎么管理长期记忆的？"})
        check("search_papers 第一名是 MemGPT", text.startswith("[") and json.loads(text)[0]["paper"] == "MemGPT")
        text = await call(client, "get_paper_text", {"paper": "MemGPT"})
        check("get_paper_text 能取到全文", text.startswith("[第1页]"))
        text = await call(client, "add_paper", {"arxiv_id": "2310.08560"})
        check(f"再加一次会被拒绝：{text[:40]}", text.startswith("错误："))

    print("\n--- 5. 重启服务器，MemGPT 还在 ---")
    async with Client(make_server()) as client:
        text = await call(client, "search_papers", {"query": "长期记忆", "k": 2, "paper": "MemGPT"})
        check("能检索到 MemGPT 的片段", text.startswith("[") and len(json.loads(text)) == 2)

        print("\n--- 6. 论文库满了 ---")
        papers = read_list()
        while len(papers) < 20:        # 用假的论文把清单凑到 20 篇
            papers.append({"short": f"fake{len(papers)}", "title": "fake", "arxiv_id": f"0000.000{len(papers)}"})
        with open(f"{TEST_DIR}/papers.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(papers, ensure_ascii=False))
        text = await call(client, "add_paper", {"arxiv_id": "1706.03762"})
        check(f"拒绝：{text[:60]}", text.startswith("错误：") and "上限" in text)

    print()
    check("真正的论文库没有被动到", not os.path.exists("papers/MemGPT.pdf"))
    print(f"\n★ 通过 {passed}/{total}")

asyncio.run(main())