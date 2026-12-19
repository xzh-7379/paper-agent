# 运行日志：每个节点跑完，往 logs/run.jsonl 写一行
import json                      # 把字典变成 JSON 文字
import os                        # 建 logs 文件夹
import time                      # 计时：time.perf_counter() 返回秒数，前后一减就是耗时
import inspect                   # inspect.iscoroutinefunction(func)：func 是 async def 就返回 True
from datetime import datetime    # datetime.now().strftime(...) 得到「几点几分」

LOG_PATH = "logs/run.jsonl"      # 日志文件

# 当前这个节点调用过的工具。wrapper 开始时清空，library_client.call_tool 每调一次工具就往里加一个名字
current = {"tools": []}


# record 是一个字典，比如 {"node": "retrieve", "seconds": 0.8}
def write_log(record):
    os.makedirs("logs", exist_ok=True)                 # 建文件夹，已经有了也不报错
    line = json.dumps(record, ensure_ascii=False)      # 字典 → 一行 JSON 文字，中文正常显示
    with open(LOG_PATH, "a", encoding="utf-8") as f:   # "a"：接在末尾写，不覆盖前面的
        f.write(line + "\n")                           # write 不会自动换行，要自己加


# 造一个新节点：调用原来的节点 func，前后计时，写一行日志
# name 是节点名（写进日志用），func 是原来的节点函数
def logged(name, func):
    async def wrapper(state, config):          # state 和 config 都由 LangGraph 自动传进来
        # 1. 清空工具记录，记下开始时间
        current["tools"] = []
        start = time.perf_counter()

        # 2. 调原来的节点，拿到它返回的字典
        if inspect.iscoroutinefunction(func):   # func 是 async def
            result = await func(state)
        else:                                    # func 是普通 def
            result = func(state)

        # 3. 算耗时，保留 2 位小数
        seconds = round(time.perf_counter() - start, 2)

        # 4. 拼成字典，写一行日志
        write_log({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "thread_id": config["configurable"]["thread_id"],
            "node": name,
            "seconds": seconds,
            "tools": current["tools"],          # 这个节点跑的过程中调过的工具
        })

        # 5. 原来节点返回什么，就交回什么
        return result

    return wrapper