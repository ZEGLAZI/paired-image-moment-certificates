"""Package-relative paths for numerical verification and pixel experiments."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
W=ROOT/'work'
W.mkdir(exist_ok=True)
R.mkdir(exist_ok=True)

LEVELS=(4,2,1)
LKEYS=tuple(f'L{k}' for k in LEVELS)
CKEYS=tuple(f'C{s}{k}' for s in range(3) for k in LEVELS)
