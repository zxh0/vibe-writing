#!/usr/bin/env python3
"""把 chapters/ 下的分章 Markdown 合并成完整的 Book.md。

一份代码，全工作区共用：书目录里不再各存一份，直接调这个文件。按仓库的规矩，
脚本不 fork，书与书之间的差异靠自动识别，不靠各存一份。

用法（先 cd 进书目录，脚本从当前目录认书）：
    python3 ../scripts/merge.py                  # 生成 Book.md
    python3 ../scripts/merge.py -o /tmp/out.md   # 输出到指定文件
    python3 ../scripts/merge.py --check          # 只检查，不写入（有差异时退出码为 1）

两种章节命名，自动识别：

一、新约定（toyllm 系列、gpu_book）：有 _front.md
- 只合并 _front.md、_preface.md、chNN_slug.md、afterword.md、appendix.md
  和附录 x_X_slug.md（X 是一个小写字母），顺序是：扉页、前言、各章、后记、
  总附录、各分附录，同一类里按文件名排；todo.md 不是书的内容，不合并。
  附录用 x_ 开头，按字母序本来就在 ch 后面；但 afterword 按字母序会排在 ch
  前面，所以顺序不能只靠 sorted()，见 ORDER；
- 分章文件里章标题是一级标题（#），合并时整体降一级（# -> ##，## -> ###，
  依此类推），全书只保留扉页的书名一个一级标题；代码块里的 # 是注释，不动。

二、旧约定（ann_book）：没有 _front.md
- chapters/ 下的文件按文件名排序（NN_slug.md）决定章节顺序，标题不降级。

两种约定共有的：
- 每章之间自动插入分页符 <div style="page-break-after: always;"></div>；
- 分章文件里资源路径写作 ../images/xxx、../aigc/xxx，合并后统一改回 ./xxx；
- 书名下方自动插入“自动生成”提示，分章文件里不要写这行；
- 版本号（版本：vYYYY.MM.DD，在 _front.md 里）每次合并时自动更新为当天日期。
"""
import argparse
import datetime
import re
import sys
from pathlib import Path

PAGE_BREAK = '<div style="page-break-after: always;"></div>'
GENERATED_NOTICE = "<!-- 自动生成，请不要编辑！ -->"
VERSION_RE = re.compile(r"版本：v\d{4}\.\d{2}\.\d{2}")
FRONT = "_front.md"
# 书里的先后顺序：(文件名规则, 排第几)。不匹配任何一条的文件不合并。
ORDER = [
    (re.compile(r"^_front\.md$"), 0),
    (re.compile(r"^_preface\.md$"), 1),
    (re.compile(r"^ch\d+_.+\.md$"), 2),
    (re.compile(r"^afterword\.md$"), 3),
    (re.compile(r"^appendix\.md$"), 4),
    (re.compile(r"^x_[a-z]_.+\.md$"), 4),
]


def book_root() -> Path:
    """书目录靠当前目录认：合并的输入输出都相对它。"""
    if (Path.cwd() / "chapters").is_dir():
        return Path.cwd()
    sys.exit("找不到 chapters/：先 cd 进书目录再运行，比如\n"
             "  cd toyllm_book3 && python3 ../scripts/merge.py")


def rank(path: Path):  # 不写 -> int | None：系统 python3 是 3.9，不认这种写法

    return next((r for pattern, r in ORDER if pattern.match(path.name)), None)


def chapter_files(chapters: Path) -> list[Path]:
    if not (chapters / FRONT).exists():
        # 旧约定：文件名自带顺序，全收，按名字排
        files = sorted(chapters.glob("*.md"))
        if not files:
            sys.exit(f"没有找到分章文件：{chapters}")
        return files

    ranked = [(rank(p), p.name, p) for p in chapters.glob("*.md")]
    files = [p for r, _, p in sorted(t for t in ranked if t[0] is not None)]
    if not files or files[0].name != FRONT:
        sys.exit(f"没有找到扉页 {chapters / FRONT}")
    return files


def demote_headings(text: str) -> str:
    """所有标题降一级。围栏代码块里的 # 是注释，不能动。"""
    out, in_fence = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and re.match(r"^#{1,5} ", line):
            line = "#" + line
        out.append(line)
    return "\n".join(out)


def build(chapters: Path) -> str:
    files = chapter_files(chapters)
    demote = (chapters / FRONT).exists()  # 只有新约定才降标题
    parts = []
    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        # 分章文件自身不应再包含分页符和“自动生成”提示，去掉以免重复
        text = text.replace(PAGE_BREAK, "").replace(GENERATED_NOTICE, "").strip()
        # 资源路径：../images/、../aigc/ 等一律 ../ -> ./
        text = text.replace("](../", "](./").replace('src="../', 'src="./')
        if demote and path.name != FRONT:
            text = demote_headings(text)
        parts.append(text)

    merged = f"\n\n{PAGE_BREAK}\n\n".join(parts) + "\n"

    # 版本号更新为当天日期
    today = datetime.date.today().strftime("%Y.%m.%d")
    merged, count = VERSION_RE.subn(f"版本：v{today}", merged)
    if count == 0:
        print("警告：没有找到“版本：vYYYY.MM.DD”，跳过版本号更新", file=sys.stderr)

    # 在书名（一级标题）下方插入“自动生成”提示
    title, _, rest = merged.partition("\n")
    if title.startswith("# "):
        return f"{title}\n\n{GENERATED_NOTICE}\n\n{rest.lstrip()}"
    return f"{GENERATED_NOTICE}\n\n{merged}"


def main() -> None:
    root = book_root()
    chapters = root / "chapters"
    ap = argparse.ArgumentParser(description="合并分章 Markdown 为 Book.md")
    ap.add_argument("-o", "--output", type=Path, default=root / "Book.md", help="输出文件")
    ap.add_argument(
        "--check", action="store_true", help="只检查内容是否有差异（忽略版本号），不写入"
    )
    args = ap.parse_args()

    merged = build(chapters)
    count = len(chapter_files(chapters))

    if args.check:
        old = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        # 版本号每天都变，比对时忽略，只看正文是否一致
        blank = "版本：v0000.00.00"
        if VERSION_RE.sub(blank, old) != VERSION_RE.sub(blank, merged):
            print(f"{args.output} 与 chapters/ 不一致，请重新运行 merge.py")
            sys.exit(1)
        print(f"{args.output} 已是最新")
        return

    args.output.write_text(merged, encoding="utf-8")
    version = VERSION_RE.search(merged)
    suffix = f"（{version.group()[3:]}）" if version else ""
    print(f"已合并 {count} 个文件 -> {args.output}{suffix}")


if __name__ == "__main__":
    main()
