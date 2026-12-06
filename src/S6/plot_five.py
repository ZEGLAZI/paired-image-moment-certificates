"""Reproduce the external five-image proof in the paper from CIFAR-10.1 pixels."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def draw(s5,inputs,results,output):
    sys.path.insert(0,str(s5.resolve()))
    from orbits import contrast_dirs
    category=("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")
    i=1292
    base=np.load(inputs/"cifar10.1_v6_data.npy")[i]
    assert category[int(np.load(inputs/"cifar10.1_v6_labels.npy")[i])]=="frog"
    u=np.array([-5,-3,0,3,5],dtype=np.int16)
    controls=np.column_stack((u,-u,np.zeros(5,dtype=np.int16),np.full(5,3,dtype=np.int16)))
    with np.load(results/"external"/f"{i}.npz") as archive:
        ix=[np.flatnonzero((archive["train"]==t).all(1)).item() for t in controls]
        scores=archive["double"][ix]
    winners=scores.argmax(1)
    margins=scores[:,5]-scores[:,3]
    assert np.array_equal(winners,[5,3,5,3,5]) and np.all(margins[1:]*margins[:-1]<0)
    dirs=contrast_dirs(base).reshape(4,-1)
    raw=base.astype(np.int16)[None]+(controls @ dirs).reshape(-1,32,32,3)
    assert np.all((raw>=0)&(raw<=255))
    assert np.all(((raw.astype(np.int64)-base.astype(np.int64)[None])**2).sum((1,2,3))*1000<=base.size*255**2)
    pdf=canvas.Canvas(str(output),pagesize=(490,126),invariant=True)
    pdf.setTitle("Five native variants along one contrast direction")
    for k in range(5):
        x=49+98*k
        pdf.setFillColor(HexColor("#243849"))
        pdf.setFont("Helvetica",10)
        pdf.drawCentredString(x,114,"u = "+str(int(u[k])))
        image=Image.fromarray(raw[k].astype(np.uint8)).resize((224,224),Image.Resampling.NEAREST)
        pdf.drawImage(ImageReader(image),x-37,34,74,74)
        pdf.setFont("Helvetica-Bold",11)
        pdf.drawCentredString(x,19,category[winners[k]])
        pdf.setFont("Helvetica",9)
        pdf.drawCentredString(x,5,f"{margins[k]:+.4f}")
    pdf.save()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("s5","inputs","results","output"):cli.add_argument(n,type=Path)
    a=cli.parse_args()
    draw(a.s5,a.inputs,a.results,a.output)
