import asyncio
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

async def save(client, paper, content):
    result = await client.call_tool("save_note", {"paper": paper, "content": content})
    return result.content[0].text

async def main():
    if os.path.exists(TEST_DIR):
        shutil.rmtree(TEST_DIR)
    shutil.copytree("backup_9papers", TEST_DIR)
    server = StdioServerParameters(
        command=sys.executable,
        args=[os.path.abspath("library_server.py")],
        cwd=TEST_DIR,
    )
    async with Client(server) as client:
        result = await client.list_tools()
        names = [tool.name for tool in result.tools]
        print("服务器里的工具：", names)
        check("6 个工具都齐了", set(names) == {"list_papers", "search_papers", "get_paper_text",
                                              "search_arxiv", "add_paper", "save_note"})

        print("\n--- 存两次笔记 ---")
        text = await save(client, "ReAct", "第一条：推理和行动交替进行")
        print("  ", text)
        check("返回「已保存到 notes/ReAct.md」", text == "已保存到 notes/ReAct.md")
        await save(client, "ReAct", "第二条：在 HotpotQA 上做了实验")
        with open(f"{TEST_DIR}/notes/ReAct.md", "r", encoding="utf-8") as f:
            note = f.read()
        print("   ----- 文件内容 -----")
        print(note)
        check("两条都在，第二次没有盖掉第一次", "第一条" in note and "第二条" in note)
        check("写了「核对原文」的提醒", "核对原文" in note)

        print("\n--- 不该存的都要拒绝 ---")
        bad_list = [
            ("库里没有的论文", "MemGPT", "内容"),
            ("用 ../ 跑到外面去", "../../evil", "内容"),
            ("内容是空的", "ReAct", "   "),
            ("内容太长", "ReAct", "字" * 5001),
        ]
        for name, paper, content in bad_list:
            text = await save(client, paper, content)
            check(f"{name}：{text[:50]}", text.startswith("错误："))
        check("notes 里只有 ReAct.md", os.listdir(f"{TEST_DIR}/notes") == ["ReAct.md"])

    print(f"\n★ 通过 {passed}/{total}")

asyncio.run(main())
