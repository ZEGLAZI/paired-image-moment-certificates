"""The only interface to a missing query statistic is the read(index) callback."""
import numpy as np
from model import TOL
from policy import COST,CELLS,finite,choose
from shape_gate import BATCHES
FIXED=('separate','tangent','affine_tight','cone')
ACTIVE=('cheap','gradient','witness')
def recognize(g,h,v,norm2,read,mode):
    lo,hi=g.low.copy(),g.high.copy()
    trace=[];states=[];step=0
    while np.any(hi>lo):
        i,status,rival,other=g.check(h,v,norm2,lo,hi,mode if mode in FIXED else 'cone')
        states.append(status)
        if status==1:return i,trace,states
        idx,margin=finite(g,h,v,norm2,lo,hi)
        if margin>TOL:return idx,trace,states
        if mode in FIXED:
            batch=BATCHES[step];step+=1
        else:
            algo=mode if i>=0 else 'cheap'
            j=choose(g,h,v,norm2,lo,hi,i,rival,other,algo)
            batch=(j,)
        for j in batch:
            if hi[j]==lo[j]:continue
            val=read(j)
            if val<lo[j]-1e-10 or val>hi[j]+1e-10:raise ValueError('observation outside declared shape grid bounds')
            lo[j]=hi[j]=val;trace.append(j)
    return int(g.full(h,v,norm2,lo).argmax()),trace,states

def cost(trace):
    return sum(int(COST[j]) for j in trace),sum(int(CELLS[j]) for j in trace)
