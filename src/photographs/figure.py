"""Draw original KTH photographs and fixed-branch all-rival score margins."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from camera import JWS,changed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('photos',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    tag='KTH_cotton-sample_b';idx=(16,17);k=64;meta=pd.read_csv(a.study/'frames'/(tag+'.csv'))
    with np.load(a.study/'frames'/(tag+'.npz')) as file: xa,xb=file['x'][list(idx)];ha,hb=file['h'][list(idx)]
    with np.load(a.study/'models/image_galleries.npz') as file:model=JWS(file,'KTH')
    positive=pd.read_csv(a.study/'summary/positive_targets.csv');bound=positive.query("model=='JWS' and target==1").segment_bound.item()
    expected=[model.score(h,x).argmax() for h,x in ((ha,xa),(hb,xb))];assert list(model.labels[expected])==['cotton-sample_d','cotton-sample_b'] and bound>2.29e-6
    ts=np.linspace(0,1,201);ms=[]
    for t in ts:
        h=(1-t)*ha+t*hb;x=(1-t)*xa+t*xb;pair=[]
        for v,w in zip((xa,xb),expected):
            s=model.score(h,changed(x,k,v[k]));pair.append(s[w]-np.delete(s,w).max())
        ms.append(pair)
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(7.85,2.52));gs=fig.add_gridspec(1,3,width_ratios=[1,1,2.05],left=.012,right=.98,bottom=.22,top=.89,wspace=.31)
    for g,i,label in zip((0,1),idx,('Light 4 · predicted cotton d','Light 5 · predicted cotton b')):
        ax=fig.add_subplot(gs[0,g]);im=Image.open(a.photos/meta.iloc[i].source).convert('RGB').resize((224,224),Image.Resampling.BICUBIC);ax.imshow(im);ax.set_axis_off();ax.set_title(label,fontsize=8.7,pad=6);ax.text(.5,-.09,'Actual specimen: cotton b',ha='center',transform=ax.transAxes,fontsize=8)
    ax=fig.add_subplot(gs[0,2]);vv=np.array(ms)*1000
    for col,style,label,vector in zip(('#8d4533','#006d73'),('--','-'),('Light 4 shape · cotton d','Light 5 shape · cotton b'),vv.T):ax.plot(ts,vector,color=col,linestyle=style,label=label,lw=1.8)
    ax.axhline(0,color='#444444',lw=.65);ax.set_xlim(0,1);ax.set_ylabel('Winner margin (×10⁻³)',fontsize=8.5);ax.set_xlabel('Position between observed descriptors',fontsize=8.5);ax.legend(loc='best',fontsize=7.6,frameon=False);ax.grid(axis='y',alpha=.15);ax.set_title('One measured shape value per branch',fontsize=9,pad=8)
    fig.savefig(a.output,bbox_inches='tight',pad_inches=.05);plt.close(fig)

if __name__=='__main__':main()
