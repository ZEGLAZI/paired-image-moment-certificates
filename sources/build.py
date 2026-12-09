"""Compile the article and supplement, resolve cross-document references.

Requires Tectonic, or a configured TeX Live installation with xelatex.
The article requires an installed Times New Roman font (not distributed here).
Does not execute experiments. Tectonic runs with --only-cached and --untrusted.
Install any missing TeX packages separately before building; compilation makes no resource downloads.
"""
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
latex = os.environ.get("XELATEX")
tectonic = None if latex else (os.environ.get("TECTONIC") or shutil.which("tectonic"))
latex = latex or shutil.which("xelatex")
if tectonic is None and latex is None:
    raise SystemExit("Install Tectonic or a configured TeX Live installation.")

for cycle in range(3):
    for name in ("main", "supplement"):
        print(f"Pass {cycle + 1}: {name}.tex", flush=True)
        command = ([tectonic, "-X", "compile", f"{name}.tex", "--only-cached", "--untrusted", "--keep-logs", "--keep-intermediates"]
                   if tectonic else
                   [latex, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"])
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (ROOT / f"{name}_build_stdout.txt").write_text(result.stdout + result.stderr)
        if result.returncode:
            print("\n".join((result.stdout + result.stderr).splitlines()[-35:]))
            raise SystemExit(result.returncode)

issues = []
for name in ("main", "supplement"):
    log = (ROOT / f"{name}.log").read_text(errors="replace")
    for line in log.splitlines():
        if re.search(r"undefined|multiply defined|Overfull", line, re.I):
            issues.append(f"{name}: {line}")
if issues:
    print("\n".join(issues))
    raise SystemExit("Resolve the reported typesetting issues before release.")
for name, destination in (
    ("main", "PR_Consolidated_Manuscript.pdf"),
    ("supplement", "PR_Consolidated_Supplement.pdf"),
):
    shutil.copyfile(ROOT / f"{name}.pdf", ROOT / destination)
print("Article and supplement compiled with resolved references and no overfull boxes.")
