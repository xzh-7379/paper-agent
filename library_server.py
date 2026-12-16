import json                        # 读 papers.json，把结果转成 JSON 文字
import re                          # 用正则去掉编号后面的 v1、v2
import arxiv                       # 搜 arXiv，阶段 0 下载论文时用过

from mcp.server import MCPServer   # 官方 SDK 的服务器类
import knowledge                   # 检索函数，import 时会加载论文库

mcp = MCPServer("paper-library", log_level="WARNING")   # 只打印警告和报错
MAX_K = 10                         # 一次最多返回几块
MAX_ARXIV = 10                                # 一次最多搜几篇
arxiv_client = arxiv.Client(page_size=10)     # 向 arXiv 发请求的客户端，自动间隔 3 秒

# 读论文清单，返回列表
def load_papers():
    with open("papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)
    return papers

@mcp.tool()                        # 登记成工具，括号不能少
def list_papers() -> str:
    """列出论文库里现有的全部论文，包括简称、标题和 arXiv 编号。"""
    list = []
    papers = load_papers()
    return json.dumps(papers, ensure_ascii=False)  # 列表 → JSON 文字


@mcp.tool()
def search_papers(query: str, k: int = 3, paper: str = "") -> str:
    """在论文库里检索和问题相关的论文片段，返回 JSON 列表，按距离从小到大排（距离越小越相关）。
    query 是检索内容，中英文都可以；k 是返回几块，1 到 10；
    paper 是论文简称，填了就只在这一篇里检索，不填就在全库检索。"""
    # 1. 检查检索内容
    if query.strip() == "":
        return "错误：检索内容不能为空"

    # 2. 检查 k
    if k < 1 or k > MAX_K:
        return f"错误：k 要在 1 到 {MAX_K} 之间"

    # 3. 处理论文简称
    if paper == "":
        paper = None                          # knowledge.search 用 None 表示全库
    else:
        names = [p["short"] for p in load_papers()]
        if paper not in names:
            return f"错误：论文库里没有 {paper}，现有：{'、'.join(names)}"

    # 4. 检索（要联网，可能出错）
    try:
        results = knowledge.search(query, k, paper)
    except Exception as e:
        return f"错误：检索失败，{e}"

    # 5. 整理成普通字典，转成文字
    chunks = []
    for doc, score in results:
        chunks.append({
            "paper": doc.metadata["paper"],
            "page": doc.metadata["page"],
            "score": score,
            "text": doc.page_content,
        })
    return json.dumps(chunks, ensure_ascii=False)


@mcp.tool()
def get_paper_text(paper: str) -> str:
    """取一篇论文的全文，每页开头标有 [第X页]。全文很长，只在需要总结整篇论文时才用；
    只问论文里的某个点，用 search_papers。paper 是论文简称，必须是论文库里有的。"""
    # 1. 只允许清单里有的简称（也挡住了 ../ 这种路径）
    names = [p["short"] for p in load_papers()]
    if paper not in names:
        return f"错误：论文库里没有 {paper}，现有：{'、'.join(names)}"

    # 2. 读全文，读不出来就把原因返回去
    try:
        return knowledge.get_full_text(paper)
    except Exception as e:
        return f"错误：读取全文失败，{e}"


@mcp.tool()
def search_arxiv(query: str, max_results: int = 5) -> str:
    """去 arXiv 搜论文，返回 JSON 列表，每篇有 arXiv 编号、标题、年份、摘要开头、是否已在论文库里（in_library）。
    query 用英文关键词或英文标题，中文搜不到；max_results 是最多返回几篇，1 到 10。
    只搜索，不会下载，也不会加进论文库。"""

    if query.strip() == "" or max_results < 1 or max_results > MAX_ARXIV:
        return f"错误：问题不应为空或返回结果数应在1到{MAX_ARXIV} 之间"

    try:
        search = arxiv.Search(query=query, max_results=max_results)
        results = list(arxiv_client.results(search))
    except Exception as e:
        return f"错误：{e}"

    if len(results) < 1:
        return "错误：arXiv 上没有找到，换几个英文关键词再试"

    # 4. 整理成普通字典，转成文字
    library_ids = [p["arxiv_id"] for p in load_papers()]  # 库里已有论文的编号
    papers = []
    for r in results:
        arxiv_id = re.sub(r"v\d+$", "", r.get_short_id())  # 2310.08560v2 → 2310.08560
        papers.append({
            "arxiv_id": arxiv_id,
            "title": " ".join(r.title.split()),  # 去掉标题里的换行
            "year": r.published.year,
            "summary": " ".join(r.summary.split())[:300],  # 去掉换行，只留前 300 个字
            "in_library": arxiv_id in library_ids,  # 已经在库里就是 True
        })
    return json.dumps(papers, ensure_ascii=False)



if __name__ == "__main__":
    mcp.run()                      # 启动服务器，等别人来调用