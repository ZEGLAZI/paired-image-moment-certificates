"""Draw article figures from archived image and timing measurements."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
base=Path(__file__).resolve().parent
single_review=base/'jws_lumi'; lumi=single_review if single_review.is_dir() else base.parent/'jws_lumi'
figdir=Path(sys.argv[1]) if len(sys.argv)>1 else base/'source'/'figures';figdir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'axes.labelsize':8.4,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65})
navy='#183a51'; teal='#12685f'; orange='#a94324'; gray='#62707a'
stem=lumi/'results'/'continuous'/'Cloth3_projected'
with np.load(stem.with_suffix('.npz')) as file: a,b=file['a'],file['b']
proof=base/'verification/results' if (base/'verification/results').is_dir() else base.parent/'jws_revision/verification/results'
bounds=pd.read_csv(proof/'image_margins.csv')
cloth=bounds[(bounds['pair']=='Cloth3_projected')&(bounds['estimator']=='continuous')].groupby('side')[['observed_margin_lower','ball_margin_lower']].min().loc[['a','b']]
crop=np.s_[64:160,64:160];delta=(255*(a[:,:,0]-b[:,:,0]))[crop];v=float(np.ceil(np.abs(delta).max()*10)/10)
fig,axs=plt.subplots(1,4,figsize=(7.1,2.13),gridspec_kw={'width_ratios':[1,1,1,1.34]},layout='constrained')
for ax,im,title in zip(axs[:2],(a[crop],b[crop]),('A  predicted Cloth3','B  predicted Carpet2')):
 ax.imshow(np.clip(im,0,1),interpolation='nearest');ax.set_axis_off();ax.set_title(title,loc='left',size=8.5,fontweight='bold',color=navy,pad=5)
ax=axs[2];q=ax.imshow(delta,interpolation='nearest',cmap='RdBu_r',norm=TwoSlopeNorm(0,-v,v));ax.set_axis_off();ax.set_title('C  Red difference',loc='left',size=8.5,fontweight='bold',color=navy,pad=5)
# Use a small inset to keep the crop panels exactly the same height.
cbax=ax.inset_axes([.02,-.20,.96,.06]);cb=fig.colorbar(q,cax=cbax,orientation='horizontal',ticks=[-v,0,v]);cb.ax.tick_params(labelsize=7,pad=1,length=2.3);cb.outline.set_visible(False);cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
ax=axs[3];ix=np.arange(2);w=.34;ax.bar(ix-w/2,cloth.observed_margin_lower.to_numpy()*1e4,w,color='#bdcbd3',edgecolor='#8395a0',label='Observed',linewidth=.65);ax.bar(ix+w/2,cloth.ball_margin_lower.to_numpy()*1e4,w,color=teal,label='Certified');ax.set_ylim(0,2.6);ax.set_yticks([0,1,2]);ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True);ax.set_xticks(ix,['Cloth3','Carpet2'],fontsize=7.6);ax.legend(loc='upper right',frameon=False,fontsize=7.1,handlelength=1);ax.set_title('D  Winner margins',loc='left',size=8.5,fontweight='bold',color=navy,pad=5);ax.set_ylabel(r'Margin ($\times 10^{-4}$)',fontsize=7.9);fig.savefig(figdir/'Figure_1.pdf',dpi=420,bbox_inches='tight',pad_inches=.05);plt.close(fig)
raw=pd.read_csv(proof/'timing_contrasts.csv').set_index(['base','method'])
comps=[('direct','witness','Direct → witness order'),('all','witness','Staged full → witness order'),('direct','gradient','Direct → gradient order'),('gradient','witness','Gradient → witness order'),('affine_tight','cone','Affine → quadratic, same order')]
fig,ax=plt.subplots(figsize=(6.55,2.42),layout='constrained');ax.axvline(0,color='#273d49',linewidth=.8,linestyle=(0,(3,3)));ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for i,(c,d,l) in enumerate(comps):
 y=len(comps)-1-i;v=raw.loc[(c,d)];x=v.saved_ms;cc=teal if v.lower_ms>0 else gray;ax.errorbar(x,y,xerr=np.array([[x-v.lower_ms],[v.upper_ms-x]]),fmt='o',ms=4.8,capsize=3,color=cc,elinewidth=1.6);ax.text(3.77,y,f'{x:+.2f}',ha='right',va='center',color=cc,fontsize=8)
ax.set_yticks(list(range(4,-1,-1)),[c[2] for c in comps]);ax.tick_params(axis='y',length=0,pad=5);ax.spines['left'].set_visible(False);ax.set_xlim(-1,3.83);ax.set_xticks([-1,0,1,2,3]);ax.set_ylim(-.5,4.55);ax.set_xlabel('Paired end-to-end time saved (ms per image)');fig.savefig(figdir/'Figure_2.pdf',bbox_inches='tight',pad_inches=.05);plt.close(fig)
