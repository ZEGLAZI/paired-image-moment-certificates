"""Run all experimental additions from the supplied S4 and verified external assets."""
import argparse
import subprocess
import sys
from pathlib import Path


def main(s4,inputs,root):
    s4,inputs,root=(Path(p).resolve() for p in (s4,inputs,root))
    root.mkdir(exist_ok=True,parents=True)
    script=Path(__file__).resolve().parent
    def run(name,*args):
        subprocess.run([sys.executable,str(script/name),*map(str,args)],check=True)
    run("fidelity.py",root)
    for model in ("paper","haar","net20","net56"):
        panels=("selected","controls","fresh") if model.startswith("net") else ("selected","controls")
        for panel in panels:run("orbits.py",s4,inputs,root,panel,model)
    for panel in ("discovery","confirmation","external"):
        for model in ("net20","net56"):run("dense.py",s4,inputs,root,panel,model)
    for panel in ("confirmation","external"):
        for model in ("net20","net56"):run("surrogate.py",s4,inputs,root,panel,model)
    run("norb.py",s4/"results",root)
    run("verify_degree.py",root)
    run("check_surrogate.py",root)
    run("check_norb.py",s4/"results",root)
    run("measures.py",root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("s4","inputs","out"):p.add_argument(k)
    o=p.parse_args()
    main(o.s4,o.inputs,o.out)
