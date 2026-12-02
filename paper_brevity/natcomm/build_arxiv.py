#!/usr/bin/env python3
"""Build the arXiv package of the brevity paper from main_v2.tex and si_v2.pdf.

arXiv runs pdflatex once per pass without bibtex and without the xr-hyper link to the SI, so the package
  - resolves every \\sref{label} to its number in si_v2.aux (compile si_v2.tex and main_v2.tex first),
  - ships the bibliography as main.bbl,
  - copies the figures to figures/ and the compiled SI to si.pdf, appended to the paper with pdfpages,
  - drops comment lines (internal notes) from the source.
    python3 paper_brevity/natcomm/build_arxiv.py [YYYYMMDD]  ->  arxiv_brevity_<stamp>/ and .zip at the repo root
"""
import re, shutil, subprocess, sys, zipfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # paper_brevity/natcomm
ROOT = HERE.parent.parent                              # repo root
FIG = HERE.parent / "figures"
stamp = sys.argv[1] if len(sys.argv) > 1 else date.today().strftime("%Y%m%d")
OUT = ROOT / f"arxiv_brevity_{stamp}"

labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", (HERE / "si_v2.aux").read_text()))
src = (HERE / "main_v2.tex").read_text()


def sref(m):
    key = m.group(1)
    if key not in labels:
        sys.exit(f"SI label {key} not found in si_v2.aux")
    return labels[key]


src = re.sub(r"\\sref\{([^}]+)\}", sref, src)
src = src.replace("\\usepackage{xr-hyper}\n", "").replace("\\externaldocument[S-]{si_v2}\n", "")
src = src.replace("\\newcommand{\\sref}[1]{\\ref{S-#1}}\n", "")
src = src.replace("\\graphicspath{{../figures/}}", "\\graphicspath{{figures/}}")
src = src.replace("\\usepackage[hidelinks]{hyperref}", "\\usepackage{pdfpages}\n\\usepackage[hidelinks]{hyperref}")
src = src.replace("\\bibliography{../refs}", "\\bibliography{refs}")
src = src.replace("\\end{document}", "\\clearpage\n\\includepdf[pages=-]{si.pdf}\n\\end{document}")
# drop whole-line comments; keep '%' that ends a line inside commands (no text after it is lost)
src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%")) + "\n"
src = re.sub(r"(?<!\\)%[ ][^\n]*", "%", src)      # trailing prose comments -> bare '%'

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "figures").mkdir(parents=True)
(OUT / "main.tex").write_text(src)
for f in sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", src))):
    shutil.copy(FIG / f, OUT / "figures" / f)
shutil.copy(HERE / "si_v2.pdf", OUT / "si.pdf")
shutil.copy(HERE.parent / "refs.bib", OUT / "refs.bib")
for bst in ("naturemag.bst",):
    p = HERE / bst
    if p.exists():
        shutil.copy(p, OUT / bst)


def run(*cmd):
    subprocess.run(cmd, cwd=OUT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


run("pdflatex", "-interaction=nonstopmode", "main.tex"); run("bibtex", "main")
run("pdflatex", "-interaction=nonstopmode", "main.tex"); run("pdflatex", "-interaction=nonstopmode", "main.tex")
log = (OUT / "main.log").read_text(errors="ignore")
undef = len(re.findall(r"undefined", log))
pages = subprocess.run(["pdfinfo", "main.pdf"], cwd=OUT, capture_output=True, text=True).stdout
npages = re.search(r"Pages:\s+(\d+)", pages).group(1)
shutil.copy(OUT / "main.pdf", ROOT / f"arxiv_brevity_preview_{stamp}.pdf")
for f in ("refs.bib", "main.aux", "main.log", "main.out", "main.blg", "main.pdf", "naturemag.bst"):
    (OUT / f).unlink(missing_ok=True)
z = ROOT / f"arxiv_brevity_{stamp}.zip"
z.unlink(missing_ok=True)
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(OUT))
print(f"wrote {z.name}: {npages} pages, undefined references/labels: {undef}")
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(OUT)}  {p.stat().st_size // 1024} kB")
