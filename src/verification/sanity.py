"""Exercise the failure cases of the spectral and signed-support checks."""
from flint import arb,arb_mat
import numpy as np
from balls import vec,col,GUARD,require
from minima import Domain,prove_spd,verified_shift,cell_witness_grid,decode_witnesses,check_identity


def witness_regressions():
    values,rows=cell_witness_grid(np.array([0.,4.,8.]),4,0.,1.)
    require(np.array_equal(values,np.arange(9)),"incorrect assigned cell means")
    for value,record in zip(values,rows.itertuples()):
        concrete=[4*record.lower_code]*(record.cells-record.cells_at_upper_code)
        concrete+=[4*(record.lower_code+1)]*record.cells_at_upper_code
        require(np.mean(concrete)==value,"cell allocation does not decode to its claimed value")
    grids=[values]*9
    observed=np.array([-0.,1.,2.,3.,4.,5.,6.,7.,8.])
    good=np.array([[-1,0,1,2,3,4,5,6,7]])
    decoded=decode_witnesses(observed,[1],good,grids)[0]
    require(np.signbit(decoded[0]) and np.array_equal(decoded[1:],np.arange(8)),
            "measured bits or discrete values not retained")
    cases=[]
    for k,index in [(1,-2),(1,-1),(1,len(values)),(0,0)]:
        invalid=good.copy()
        invalid[0,k]=index
        cases.append(([1],invalid))
    fractional=good.astype(float)
    fractional[0,1]=0.5
    cases.extend([([1],fractional),([-1],good),([512],good)])
    for masks,codes in cases:
        try:
            decode_witnesses(observed,masks,codes,grids)
        except ArithmeticError:
            continue
        raise RuntimeError("malformed witness accepted")
    try:
        check_identity(arb(1),arb(1)+GUARD/100)
    except ArithmeticError:
        pass
    else:
        raise RuntimeError("inconsistent point identities accepted")


def run():
    # The negative numerator attains its minimum in the interior, at z=0.
    box=Domain(arb(1),vec([-1]),vec([1]))
    b,which=box.support(vec([-1,0]),np.array([0.]))
    require(which=='polar' and b.contains(-1),"negative support at the interior")
    vertex=(2*arb(1)).sqrt()/(-2)
    require(b<vertex,"vertex-only negative support would be unsafe")
    b,which=box.support(vec([1,0]),None)
    require(which=='vertices' and abs(b-(arb(1)/2).sqrt())<arb('1e-32'),
            "positive sign support")
    q=arb_mat([[1,2],[2,1]])
    require(not prove_spd(q),"indefinite shift accepted")
    shift,p=verified_shift(q)
    require(shift<-1 and prove_spd(p),"failed to certify spectral minorant")
    uncertain=arb(str('1e-8 +/- 1e-12'))
    require(not uncertain>GUARD,"accepted a threshold-straddling result")
    try:
        from balls import exact
        exact(np.nan)
    except ArithmeticError:
        pass
    else:
        raise RuntimeError("nonfinite data accepted")
    witness_regressions()
    print("Support, spectral, threshold, common-input identity and discrete witness checks passed.")


if __name__=='__main__':
    run()
