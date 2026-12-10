"""第十三章：把一整份代码切成块，三种检索共用的底座。

语料默认是本书`code/book/`下前十二章的Python文件。不含本章自己，
否则检索会把答案指回正在写的这一章。
"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CORPUS", os.path.dirname(HERE))
SKIP_DIRS = {"__pycache__", ".git", "data", os.path.basename(HERE)}

MAX_CHUNK_LINES = 60
MIN_CHUNK_LINES = 8


def files(root=ROOT):
    """列出语料里的Python文件，路径相对于root，按字母序。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name.endswith(".py"):
                path = os.path.join(dirpath, name)
                out.append(os.path.relpath(path, root))
    return out


def chunk_file(rel, text, max_lines=MAX_CHUNK_LINES):
    """按顶层def/class切块，太长的函数再按行切开。

    切块只认行，不解析语法：这一章要比的是检索，不是Python解析。
    每块前面带一行`# 路径:起始行`，模型引用时不用自己数。
    """
    lines = text.splitlines()
    if not lines:
        return []
    starts = [0]
    for i, line in enumerate(lines):
        if i == 0:
            continue
        top = re.match(r"^(def |class |@)", line)
        if top and i - starts[-1] >= MIN_CHUNK_LINES:
            starts.append(i)
    starts.append(len(lines))
    out = []
    for a, b in zip(starts, starts[1:]):
        piece = lines[a:b]
        for j in range(0, len(piece), max_lines):
            part = piece[j:j + max_lines]
            if not part:
                continue
            start = a + j + 1
            body = "\n".join(part)
            out.append({"path": rel, "start": start,
                        "end": start + len(part) - 1,
                        "text": f"# {rel}:{start}\n{body}"})
    return out


def chunks(root=ROOT):
    out = []
    for rel in files(root):
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            out.extend(chunk_file(rel, f.read()))
    return out


WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text):
    """英文按标识符，中文按二元组；两边都不做词干化。

    标识符再拆一次驼峰和下划线，`tool_calls`和`toolCall`因此能碰上。
    `tool_calls`本身也留一份，整体匹配往往比拆开更准。
    """
    out = []
    for word in WORD.findall(text):
        low = word.lower()
        out.append(low)
        for part in CAMEL.findall(word):
            part = part.lower()
            if part != low:
                out.append(part)
    for run in CJK_RUN.findall(text):
        out.extend(run[i:i + 2] for i in range(len(run) - 1))
        if len(run) == 1:
            out.append(run)
    return out


class Index:
    """一个词袋索引：tf-idf加权，余弦相似度。

    没有矩阵，也没有numpy。四百来个块、七千来个词，纯Python够快，
    读者能一眼看出每一步在算什么。真正的嵌入模型替换掉的只有
    `vector()`这一步，其余流程一模一样。
    """

    def __init__(self, pieces=None):
        self.pieces = pieces if pieces is not None else chunks()
        self.docs = [tokenize(p["text"]) for p in self.pieces]
        df = {}
        for doc in self.docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        n = len(self.docs)
        self.idf = {t: math.log((n + 1) / (d + 0.5)) for t, d in df.items()}
        self.vectors = [self.vector(doc) for doc in self.docs]

    def vector(self, tokens):
        tf = {}
        for term in tokens:
            tf[term] = tf.get(term, 0) + 1
        vec = {}
        for term, count in tf.items():
            weight = (1 + math.log(count)) * self.idf.get(term, 0)
            if weight:
                vec[term] = weight
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def search(self, query, k=5):
        q = self.vector(tokenize(query))
        scored = []
        for piece, vec in zip(self.pieces, self.vectors):
            small, big = (q, vec) if len(q) < len(vec) else (vec, q)
            score = sum(w * big.get(t, 0.0) for t, w in small.items())
            if score:
                scored.append((score, piece))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:k]


if __name__ == "__main__":
    fs = files()
    cs = chunks()
    chars = sum(len(p["text"]) for p in cs)
    print(f"{len(fs)} files, {len(cs)} chunks, {chars} chars")
    idx = Index(cs)
    print(f"{len(idx.idf)} terms")
