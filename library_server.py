import json                        # 读 papers.json，把结果转成 JSON 文字
import re                          # 用正则去掉编号后面的 v1、v2
import arxiv                       # 搜 arXiv，阶段 0 下载论文时用过
from mcp.server import MCPServer   # 官方 SDK 的服务器类

import knowledge                   # 检索函数，import 时会加载论文库
import os                          # 拼路径、删文件
import requests                    # 下载 PDF，阶段 0 用过
import time                        # 重试前等几秒
from datetime import datetime      # 笔记上记时间


mcp = MCPServer("paper-library", log_level="WARNING")   # 只打印警告和报错
MAX_K = 10                                    # 一次最多返回几块
MAX_ARXIV = 10                                # 一次最多搜几篇
arxiv_client = arxiv.Client(page_size=10)     # 向 arXiv 发请求的客户端，自动间隔 3 秒
MAX_PAPERS = 20                               # 论文库最多放几篇
MAX_PAGES = 60                                # 一篇最多多少页，太长会花很多 embedding 额度
MAX_NOTE = 5000                               # 一条笔记最多多少字


# 下载 PDF 存到 pdf_path；连接断开或 20 秒没收到数据就重试，最多 3 次；还不行就抛异常，由 add_paper 接住
def download_pdf(url, pdf_path):
    for i in range(3):
        try:
            response = requests.get(url, timeout=20)
            break                              # 成功了，不用再试
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if i == 2:                         # 第 3 次还失败，把错误抛出去
                raise
            time.sleep(3)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError("下载到的不是 PDF")
    with open(pdf_path, "wb") as f:
        f.write(response.content)


# 删掉没通过检查的 PDF
def delete_pdf(pdf_path):
    if os.path.exists(pdf_path):
        os.remove(pdf_path)


# 根据标题生成简称：取冒号前面的部分，最多 5 个词，用 - 连起来
# 「MemGPT: Towards LLMs as …」→ MemGPT。
# 变成文件名，只留字母、数字和横线，就不会出现../这种路径。
def make_short(title):
    front = title.split(":")[0]
    words = re.findall(r"[A-Za-z0-9-]+", front)     # 只留字母、数字、横线
    return "-".join(words[:5])


# 读论文清单，返回列表
def load_papers():
    with open("papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)
    return papers


# 把论文清单写回 papers.json
def save_papers(papers):
    with open("papers.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(papers, ensure_ascii=False, indent=2))


@mcp.tool()                        # 登记成工具，括号不能少
def list_papers() -> str:
    """列出论文库里现有的全部论文，包括简称、标题和 arXiv 编号。"""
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
        return f"错误：arXiv 搜索失败，{e}"

    if len(results) < 1:
        return "错误：arXiv 上没有找到，换几个英文关键词再试"

    # 整理成普通字典，转成文字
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


@mcp.tool()
def add_paper(arxiv_id: str) -> str:
    """把一篇 arXiv 论文下载下来，加进论文库。会改动论文库，执行前需要用户确认。
    arxiv_id 是 arXiv 编号，比如 2310.08560，要用 search_arxiv 查到的编号，不要自己编。"""
    arxiv_id = re.sub(r"v\d+$", "", arxiv_id.strip())     # 去掉空格和版本号
    papers = load_papers()

    # 1. 编号格式不对
    if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", arxiv_id):
        return "错误：arXiv 编号格式不对，应该像 2310.08560"

    # 2. 已经在库里
    for p in papers:
        if p["arxiv_id"] == arxiv_id:
            return f"错误：这篇已经在论文库里了，简称是 {p['short']}"

    # 3. 论文库满了
    if len(papers) >= MAX_PAPERS:
        return f"错误：论文库已经有 {len(papers)} 篇，达到上限，不能再加"

    # 4. 按编号去 arXiv 查
    try:
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(arxiv_client.results(search))
    except Exception as e:
        return f"错误：查询 arXiv 失败，{e}"
    if len(results) == 0:
        return f"错误：arXiv 上找不到编号 {arxiv_id}"
    r = results[0]

    # 5. 生成简称，和库里的重名就在后面加上编号
    title = " ".join(r.title.split())
    short = make_short(title)
    #    比较时不分大小写：Mac 上 React.pdf 和 ReAct.pdf 是同一个文件
    names = [p["short"].lower() for p in papers]
    if short == "" or short.lower() in names:
        short = f"{short}-{arxiv_id}".strip("-")

    # 6. 下载 PDF，一页一页读成文字
    pdf_path = os.path.join("papers", f"{short}.pdf")
    try:
        download_pdf(r.pdf_url, pdf_path)
        docs = knowledge.read_pages(pdf_path, short)
    except Exception as e:
        delete_pdf(pdf_path)
        return f"错误：下载或读取 PDF 失败，{e}"

    # 7. 检查页数，没通过就把刚下载的 PDF 删掉
    if len(docs) == 0:
        delete_pdf(pdf_path)
        return "错误：这个 PDF 里读不出文字"
    if len(docs) > MAX_PAGES:
        delete_pdf(pdf_path)
        return f"错误：这篇有 {len(docs)} 页，超过上限 {MAX_PAGES} 页"

    # 8. 存进向量库（分批算向量，超过 50 块会等 60 秒）
    try:
        count = knowledge.add_docs(docs)
    except Exception as e:
        delete_pdf(pdf_path)
        return f"错误：加进向量库失败，论文库没有变化，{e}"

    # 9. 向量存好了，最后才登记到清单里
    papers.append({"short": short, "title": title, "arxiv_id": arxiv_id})
    save_papers(papers)
    return f"已下载并加入论文库：{short}（{title}），共 {count} 个片段"


@mcp.tool()
def save_note(paper: str, content: str) -> str:
    """把内容存成某篇论文的笔记。paper 是论文简称，必须是论文库里有的；content 是要保存的完整内容。
    同一篇论文再次保存，会接在原来的笔记后面，不会覆盖。文件名由程序决定，不用提供。"""
    # 1. 只允许清单里有的简称，文件名就不会跑到别处去
    names = [p["short"] for p in load_papers()]
    if paper not in names:
        return f"错误：论文库里没有 {paper}，现有：{'、'.join(names)}"

    # 2. 检查内容
    if content.strip() == "":
        return "错误：笔记内容不能为空"
    if len(content) > MAX_NOTE:
        return f"错误：笔记有 {len(content)} 个字，超过上限 {MAX_NOTE} 个字"

    # 3. 写文件，"a" 表示接在后面写
    note_path = os.path.join("notes", f"{paper}.md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        os.makedirs("notes", exist_ok=True)
        with open(note_path, "a", encoding="utf-8") as f:
            f.write(f"## {now}\n\n（由助手生成，引用前请核对原文）\n\n{content.strip()}\n\n")
    except Exception as e:
        return f"错误：保存笔记失败，{e}"
    return f"已保存到 {note_path}"


if __name__ == "__main__":
    mcp.run()                      # 启动服务器，等别人来调用