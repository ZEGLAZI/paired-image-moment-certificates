import ctypes,subprocess
import numpy as np
from numpy.ctypeslib import ndpointer
from dataset import ROOT,W
from shape_gate import ShapeGate
MODES={'separate':0,'tangent':1,'affine_tight':2,'cone':3}
def build():
    so=W/'decision.so';src=ROOT/'decision.cpp'
    if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fPIC','-shared',str(src),'-Wl,-l:liblapack.so.3','-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));f=lib.checkClass;arr=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    flag=ctypes.POINTER(ctypes.c_int)
    f.argtypes=[ctypes.c_int,arr,arr,ctypes.c_double,arr,arr,arr,arr,arr,ctypes.c_int,flag,flag,arr]
    f.restype=ctypes.c_int
    return f
class FullScore(ShapeGate):
    """Use the same gallery layout as the compiled gate for full-score evaluation."""
    def __init__(self, m):
        super().__init__(m)
        self.U = np.ascontiguousarray(self.U)


class Native(FullScore):
    def __init__(self,m):
        super().__init__(m);self.fun=build()
    def check(self,h,v,norm2,lo,hi,mode):
        state=ctypes.c_int();rival=ctypes.c_int(-1);z=np.empty(9)
        i=self.fun(self.m.n,h,v,norm2,self.U,self.m.A,self.m.prior,lo,hi,MODES[mode],ctypes.byref(state),ctypes.byref(rival),z)
        return i,state.value,rival.value,z if state.value==2 else None
