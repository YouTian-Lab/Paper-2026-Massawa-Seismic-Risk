"""控制分析图向论文目录的同步。

各绘图脚本先输出项目 PDF，再传入文件路径及论文图片目录。
只复制 manuscript.tex 正文明确引用的同名 PDF，未找到稿件时仅保留项目输出。
"""

import re
import shutil
from pathlib import Path


def sync_paper_pdf(source: Path, paper_dir: Path) -> None:
    """仅同步当前论文引用的分析图。

    source：绘图脚本生成的 PDF 路径。
    paper_dir：与 manuscript.tex 同级的 figures 目录。
    """
    manuscript = paper_dir.parent / "manuscript.tex"
    if not manuscript.is_file() or source.suffix != ".pdf":
        return

    # 忽略注释，兼容跨行的 includegraphics 及省略 PDF 扩展名的写法。
    tex = re.sub(r"(?<!\\)%[^\n]*", "", manuscript.read_text(encoding="utf-8"))
    names = re.findall(r"\\includegraphics\*?\s*(?:\[[^\]]*\]\s*)?\{\s*figures/([^{}]+?)\s*\}", tex)
    if source.name not in names and source.stem not in names:
        return

    # 项目和论文目录分开维护，避免云端运行时产生空的论文目录。
    target = paper_dir / source.name
    if source.resolve() != target.resolve():
        paper_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
