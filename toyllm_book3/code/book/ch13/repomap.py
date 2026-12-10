"""第十三章：把符号压成一张repo map，先看地图再决定读哪个文件。

做法和Aider的repo map是同一个思路，规模小一号：用`ast`抽出每个文件的
顶层定义、常量和import，一个文件一行，截到预算以内。Aider用tree-sitter
支持几十种语言，这里只要Python，标准库就够。

图里不写行号，也不写函数体。它回答的是「哪个文件里有什么名字」，
具体在哪一行、里面写了什么，交给read_file。
"""
import ast
import os

from corpus import ROOT, files

BUDGET_CHARS = int(os.environ.get("MAP_CHARS", "12000"))

ENV_NAMES = {"BASE_URL", "API_KEY", "MODEL", "MAX_TOKENS", "TRACE",
             "PRICE_HIT", "PRICE_MISS", "PRICE_OUT", "PRICE", "SYSTEM",
             "TOOLS", "PROMPT", "RULES", "MESSAGES", "BASE", "TRUNCATED"}


def signature(node):
    """函数名加参数名：`cut_point(messages, keep_recent)`。默认值不写上。"""
    args = [a.arg for a in node.args.args]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    return f"{node.name}({', '.join(args)})"


def scan(rel, root=ROOT):
    """一个文件里的顶层符号。返回(条目列表, 它import了哪些模块)。"""
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    doc = ast.get_docstring(tree) or ""
    entries, imports = [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            entries.append(signature(node))
        elif isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            tail = f"({', '.join(methods)})" if methods else ""
            entries.append(f"class {node.name}{tail}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if not (isinstance(target, ast.Name) and target.id.isupper()):
                    continue
                if target.id in ENV_NAMES or not isinstance(node.value, ast.Constant):
                    continue
                text = repr(node.value.value)
                if len(text) <= 24:
                    entries.append(f"{target.id}={text}")
        elif isinstance(node, ast.Import):
            imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return {"path": rel, "doc": doc.splitlines()[0] if doc else "",
            "entries": entries, "imports": imports}


def build(root=ROOT, budget=BUDGET_CHARS):
    """拼一张图：一个文件一行，按路径排序，超出预算就从尾巴砍。

    文件名后面缀一个 `(被N用)`，N是别的文件import它的次数。这个数就是
    Aider那张图的排序依据，只是这里拿它当提示，不改行序。
    """
    infos = [scan(rel, root) for rel in files(root)]
    stems = {os.path.splitext(os.path.basename(i["path"]))[0]: i["path"]
             for i in infos}
    used = {i["path"]: 0 for i in infos}
    for info in infos:
        for name in info["imports"]:
            if name in stems and stems[name] != info["path"]:
                used[stems[name]] += 1
    infos.sort(key=lambda i: i["path"])

    lines = ["<repo_map>",
             f"# 共{len(infos)}个文件；一个文件一行，括号里是被几个文件import"]
    for info in infos:
        doc = f" — {info['doc'][:28]}" if info["doc"] else ""
        body = "  " + ", ".join(info["entries"]) if info["entries"] else ""
        lines.append(f"{info['path']} ({used[info['path']]}){doc}{body}")
    lines.append("</repo_map>")
    text = "\n".join(lines)
    if len(text) > budget:                 # 超了就从尾巴砍，前面的章节先留
        text = text[:budget - 20] + "\n... (truncated)\n</repo_map>"
    return text


if __name__ == "__main__":
    text = build()
    print(text)
    print(f"\n{len(text)} chars", flush=True)
