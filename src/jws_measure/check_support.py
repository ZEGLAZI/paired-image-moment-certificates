"""Check both signs of ray support against analytic one-dimensional minima and feasible directions."""
import numpy as np
from cone import Rays

def run():
    rng=np.random.default_rng(11604);gaps=[];cases=[0,0]
    for i in range(500):
        H=10**rng.uniform(-1,1);lo,hi=sorted(rng.uniform(-12,12,2));g=rng.standard_normal(2)
        cand=[lo,hi]
        if g[0] and lo<=H*g[1]/g[0]<=hi:cand.append(H*g[1]/g[0])
        values=(g[0]*H+g[1]*np.array(cand))/np.hypot(H,cand);exact=float(values.min());low,x=Rays(H,np.array([lo]),np.array([hi])).minimum(g)
        assert low<=exact+1e-10 and x@g>=exact-1e-10 and lo-1e-10<=H*x[1]/x[0]<=hi+1e-10
        cases[int(exact<0)]+=1;gaps.append(exact-low)
    for i in range(80):
        H=rng.uniform(.25,8);lo,hi=np.sort(rng.uniform(-8,8,(2,2)),axis=0);ray=Rays(H,lo,hi);z=rng.uniform(lo,hi,(800,2));feasible=np.vstack((ray.vertices,ray.normalize(z)));v=rng.standard_normal(3);low,x=ray.minimum(v);assert low<=(feasible@v).min()+1e-10
        q=rng.normal(size=(3,3));q=(q+q.T)/2;shift=np.linalg.eigvalsh(q)[0]-1e-10;P=q-shift*np.eye(3);w=ray.center;gb,_=ray.minimum(v+2*P@w);bound=shift-w@P@w+gb
        actual=feasible@v+np.sum((feasible@q)*feasible,axis=1);assert bound<=actual.min()+1e-10
    print('500 analytic 1-D comparisons',cases,'nonnegative/negative; largest gap',max(gaps),'and 80 independent 2-D feasible-ray checks passed')
if __name__=='__main__':run()
