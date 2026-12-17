# 连接论文库 MCP 服务器，调用它的工具。agent.py 和评测脚本都从这里 import
import os                                              # 拼路径
import sys                                             # sys.executable：当前这个 Python
from fastmcp.client.transports import StdioTransport   # 负责启动服务器程序，和它通信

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

def to_text(result):
    if isinstance(result,str):
        return str(result)
    if isinstance(result,list):
        parts = []
        for block in result:
            if isinstance(block,dict) and "text" in block:
                parts.append(block["text"])
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(result)

async def load_tools(adapter):
    tools = await adapter.list_tools()
    for tool in tools:
        TOOLS_BY_NAME[tool.name] = tool

async def call_tool(name,args):
    if name not in TOOLS_BY_NAME:
        return f"错误：没有 {name} 这个工具，可用的工具有：{'、'.join(TOOLS_BY_NAME)}"
    try:
        result = await TOOLS_BY_NAME[name].ainvoke(args)
    except Exception as e:
        return f"错误：工具执行出错，{e}"

    # 3. 转成字符串
    return to_text(result)









