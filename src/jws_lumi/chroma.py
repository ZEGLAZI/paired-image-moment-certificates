"""Symmetric pixel-space construction for equal second-order wavelet measurements."""
import numpy as np
import torch
from vision import CKEYS,Classifier,ImageBlocks,build_transform,JWS
from features import cells,source

def moments(a,level):
    c,o,h,w=a.shape
    x=cells(a.reshape(1,c*o,h,w),level).reshape(level**2,-1,c,o).permute(0,1,3,2).reshape(level**2,-1,3)
    x=x-x.mean(1,keepdim=True);cov=source.safe_spd(torch.einsum('bnd,bne->bde',x,x)/max(1,x.shape[1]-1));q=torch.einsum('bnd,bde,bne->bn',x,torch.linalg.inv(cov),x).clamp_min(1e-8)
    return q.square().mean(1)/q.mean(1).square().clamp_min(1e-8)

def cell_masks(h,w,level):
    ids=(torch.arange(h)[:,None]//(h//level))*level+torch.arange(w)[None,:]//(w//level)
    return ids[None,:,:]==torch.arange(level**2)[:,None,None]

def smooth_logs(r):
    ratio=source.MG_RATIO.numpy()[::-1];lg=source.MG_BETA_GRID.log().numpy()[::-1]
    return np.interp(r,ratio,lg)

def raw_ratios(image,cl):
    den=np.iinfo(image.dtype).max;x=torch.tensor(np.array(image,copy=True)).permute(2,0,1).float()[None]/den
    with torch.no_grad():
        _,coeff=cl.tf(source.rgb_to_opponent(x));return [moments(coeff[s][0,...,0],level).numpy() for s in range(3) for level in (4,2,1)]

class Tangents:
    def __init__(self,img,cl,cap=40./255):
        self.base=img.copy();den=1. if img.dtype.kind=='f' else np.iinfo(img.dtype).max;x=torch.tensor(img.astype('float32')/den).permute(2,0,1).contiguous()[None];channels=x[0].numpy();self.room=np.minimum.reduce([channels[0],channels[1],1-channels[0],1-channels[1],np.full(channels[0].shape,cap)]).astype(float);available=self.room.ravel()>1e-12;self.available=available
        _,coeff=cl.tf(source.rgb_to_opponent(x)); tf=cl.tf;records=[];profiles=[];labels=[];norms=[];self.logs=[];self.result={};h0,w0=img.shape[:2]
        for scale in range(3):
            base=coeff[scale][0,...,0].detach().contiguous();c,o,h,w=base.shape; payload=[];tags=[]
            # Zero local chromatic mean and three local cross-products in each finest spatial cell.
            mask=cell_masks(h,w,4)
            for al,wgt in enumerate((torch.ones_like(base[0]),base[0],base[1],base[2])):
                for j,q in enumerate(mask):payload.append(wgt*q);tags.append(('obs',scale,al,j))
            for jj,lv in enumerate((4,2,1)):
                aa=base.clone().requires_grad_();rat=moments(aa,lv);grad=torch.autograd.grad(rat.sum(),aa)[0][1].detach();values=rat.detach().numpy();self.logs.append(smooth_logs(values));
                xp=source.MG_RATIO.numpy()[::-1];yp=source.MG_BETA_GRID.log().numpy()[::-1];inds=np.searchsorted(xp,values).clip(1,len(xp)-1);slope=np.where((values>=xp[0])&(values<=xp[-1]),(yp[inds]-yp[inds-1])/(xp[inds]-xp[inds-1]),0.);profiles.extend(list(slope/lv**2))
                for j,q in enumerate(cell_masks(h,w,lv)):payload.append(grad*q);tags.append(('shape',3*scale+jj,j,0))
            for offset in range(0,len(payload),10):
                ws=torch.stack(payload[offset:offset+10]);pert=torch.zeros((len(ws),1,h0,w0),dtype=x.dtype,requires_grad=True);co=tf(pert)[1][scale][:,0,...,0];adj=torch.autograd.grad((co*ws).sum(),pert)[0][:,0].detach().numpy();raw=(adj.reshape(len(ws),-1)[:,available]*self.room.ravel()[available]);norm=np.linalg.norm(raw,axis=1);records.append(raw/np.where(norm>1e-20,norm,1)[:,None]);norms.extend(norm.tolist());labels.extend(tags[offset:offset+10])
        self.G=np.vstack(records);self.K=self.G@self.G.T;self.tags=labels;self.norms=np.array(norms);self.grp=np.array([b if kind=='shape' else -1 for kind,b,*_ in labels]);self.slopes=np.zeros(len(labels));self.slopes[self.grp>=0]=profiles
    def direction(self,k):
        if k in self.result:return self.result[k]
        tgt=self.grp==k;others=(~tgt)&(self.norms>1e-20);w=np.where(tgt,self.norms*self.slopes,0.);mxx=np.max(abs(w))
        if not mxx:return None
        w/=mxx;gram=self.K[np.ix_(others,others)];ww,V=np.linalg.eigh(gram);part=ww>max(ww.max()*1e-10,1e-11);rhs=self.K[others]@w;w[others]=-V[:,part]@((V[:,part].T@rhs)/ww[part]);u=self.G.T@w;peak=abs(u).max()
        if peak<1e-10:return None
        d=np.zeros(self.room.size);d[self.available]=u/peak;d=d.reshape(self.room.shape)*self.room
        self.result[k]=d;return d

def images(base,d,t):
    """Integer opponent-colour pair with exactly matched floating R+G in the frozen decoder."""
    den=np.iinfo(base.dtype).max;bi=base.astype(np.int32);R,G=bi[:,:,0],bi[:,:,1];room=np.minimum.reduce([R,G,den-R,den-G]);delta=np.rint(d*t*den).astype(np.int32);delta=np.clip(delta,-room,room);scale=np.float32(den)
    def summed(z):return (R+z).astype('float32')/scale+(G-z).astype('float32')/scale
    # Candidate shifts are deterministic and preserve the original integer channel sum.
    dv=delta.copy();bad=summed(dv)!=summed(-dv)
    for step in (1,-1,2,-2,3,-3,4,-4,8,-8,16,-16,32,-32):
        if not bad.any():break
        cand=np.clip(delta+step,-room,room);good=bad&(summed(cand)==summed(-cand));dv[good]=cand[good];bad&=~good
    dv[bad]=0
    assert np.array_equal(summed(dv),summed(-dv))
    a=bi.copy();b=bi.copy();a[:,:,0]+=dv;a[:,:,1]-=dv;b[:,:,0]-=dv;b[:,:,1]+=dv
    return a.astype(base.dtype),b.astype(base.dtype)

def raw_direction(tan,k):
    w=np.where(tan.grp==k,tan.norms*tan.slopes,0.);u=tan.G.T@w;peak=abs(u).max()
    if not peak:return None
    d=np.zeros(tan.room.size);d[tan.available]=u/peak;return d.reshape(tan.room.shape)*tan.room

def frame_at(base,d,t):
    """Round the chromatic shift with a fixed floating luminance at every amplitude."""
    den=np.iinfo(base.dtype).max;bi=base.astype(np.int32);R,G=bi[:,:,0],bi[:,:,1];room=np.minimum.reduce([R,G,den-R,den-G])
    z=np.clip(np.rint(d*t*den).astype(np.int32),-room,room);scale=np.float32(den)
    def summed(s):return (R+s).astype('float32')/scale+(G-s).astype('float32')/scale
    ref=summed(0);actual=z.copy();bad=summed(z)!=ref
    for step in (1,-1,2,-2,3,-3,4,-4,8,-8,16,-16,32,-32):
        if not bad.any():break
        cand=np.clip(z+step,-room,room);good=bad&(summed(cand)==ref);actual[good]=cand[good];bad&=~good
    actual[bad]=0;assert np.array_equal(summed(actual),ref)
    bi[:,:,0]+=actual;bi[:,:,1]-=actual;return bi.astype(base.dtype)

def covariance_direction(tan, k):
    """Match the regional second-order observations only; leave all eight other shapes free."""
    mask=(tan.grp==-1)&(tan.norms>1e-20)
    weights=np.where(tan.grp==k,tan.norms*tan.slopes,0.)
    peak=np.max(np.abs(weights))
    if peak==0:return None
    weights/=peak
    gram=tan.K[np.ix_(mask,mask)]
    values,basis=np.linalg.eigh(gram)
    keep=values>max(values.max()*1e-10,1e-11)
    rhs=tan.K[mask]@weights
    weights[mask]=-basis[:,keep]@((basis[:,keep].T@rhs)/values[keep])
    v=tan.G.T@weights;peak=np.abs(v).max()
    if peak<1e-10:return None
    d=np.zeros(tan.room.size);d[tan.available]=v/peak
    return d.reshape(tan.room.shape)*tan.room
