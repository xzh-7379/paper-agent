# 连接论文库 MCP 服务器，调用它的工具。agent.py 和评测脚本都从这里 import
import os                                              # 拼路径
import sys                                             # sys.executable：当前这个 Python
from fastmcp.client.transports import StdioTransport   # 负责启动服务器程序，和它通信
import json          # 把服务端返回的 JSON 文字变回列表
import run_log       # 记下每个节点调了哪些工具

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))      # 项目文件夹
SERVER_FILE = os.path.join(PROJECT_DIR, "library_server.py")  # 服务器文件
TOOLS_BY_NAME = {}                                     # 工具名 → 工具，连上以后才装进来

# PROJECT_DIR                    +  library_dir       =  cwd
# /Users/xzh/Code/paper-agent    +  backup_9papers    =  /Users/xzh/Code/paper-agent/backup_9papers
# /Users/xzh/Code/paper-agent    +  .                 =  /Users/xzh/Code/paper-agent/.
# 准备好「怎么启动服务器」。library_dir 决定用哪个论文库：
# "." 是真正的库，"backup_9papers" 是评测用的
def make_transport(library_dir):
    return StdioTransport(
        command=sys.executable,                        # 用哪个程序运行：Python
        args=[SERVER_FILE],                            # 运行哪个服务端文件：library_server.py
        cwd=os.path.join(PROJECT_DIR, library_dir),    # 打开哪个文件夹的数据通过服务端的工具运行
    )

# 给程序用：工具返回「错误：」就抛异常，否则返回文字
async def call_library(name, args):
    text = await call_tool(name, args)
    if text.startswith("错误："):
        raise RuntimeError(text)
    return text

async def search(query, k=3, paper=""):
    text = await call_library("search_papers", {"query": query, "k": k, "paper": paper})
    return json.loads(text)

async def get_full_text(paper):
    return await call_library("get_paper_text", {"paper": paper})

async def list_papers():
    return json.loads(await call_library("list_papers",{}))


# 把工具的结果转成字符串（和第 7 课一样，了解就行）
def to_text(result):
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for block in result:
            if isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(result)


# 连上以后调用一次：问服务器有哪些工具，装进 TOOLS_BY_NAME
# adapter相当于已经连上服务器的客户端，向服务器访问都通过客户端
async def load_tools(adapter):
    tools = await adapter.list_tools()
    for t in tools:
        TOOLS_BY_NAME[t.name] = t


# 调用一个工具。不管成功还是出错，都返回字符串
async def call_tool(name, args):
    # 1. 没有这个工具
    if name not in TOOLS_BY_NAME:
        return f"错误：没有 {name} 这个工具，可用的工具有：{'、'.join(TOOLS_BY_NAME)}"

    # 记进日志：所有工具调用都经过这里，在这里记一个都漏不掉
    run_log.current["tools"].append(name)

    # 2. 调用工具，等服务器返回结果
    try:
        result = await TOOLS_BY_NAME[name].ainvoke(args)
    except Exception as e:
        return f"错误：工具执行出错，{e}"

    # 3. 转成字符串
    return to_text(result)