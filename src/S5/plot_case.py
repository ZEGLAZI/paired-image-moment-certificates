"""Redraw the displayed degree witness from the archived results and native images."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from dense import get_images
from orbits import official_test
CLASS=("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")
def csvrows(f):
    with f.open(newline="") as s:return list(csv.DictReader(s))

def figure(inputs, results, dest):
    bounds=csvrows(results/"score_error_bounds.csv")
    prefer=sorted((r for r in bounds if r["model"]=="net20" and r["status"]=="exactly_four"),
                  key=lambda r:(("external","confirmation","discovery").index(r["panel"]),int(r["source"])))
    chosen=prefer[0]; panel,source=chosen["panel"],int(chosen["source"])
    folder=results/"dense"/panel/"net20"
    with np.load(folder/f"{source}_higher.npz") as dd:
        s,logits=dd["s"],dd["fp64"]
    if panel=="external":
        x=np.load(inputs/"cifar10.1_v6_data.npy")[source]
        dataset="CIFAR-10.1 v6"
    else:
        x=official_test(inputs)[0][source]
        dataset="CIFAR-10"
    s0,images=get_images(x)
    assert np.array_equal(s,s0)
    wins=logits.argmax(1)
    evidence=json.loads((folder/f"{source}.json").read_text())
    classes=sorted(set(wins))
    rows=sorted(set(i//(len(classes)-1) for i in evidence["witness"][0]["rows"]))
    truth=int(chosen["truth"])
    first=next((i for i in rows if wins[i]==truth),rows[0])
    second=next(i for i in rows if wins[i]!=wins[first])
    diff=np.max(abs(images[first].astype(int)-images[second].astype(int)),axis=2)
    peak=int(diff.max())
    heat=np.repeat(np.rint(255*diff/max(peak,1)).astype(np.uint8)[:,:,None],3,axis=2)
    c=Canvas(str(dest),pagesize=(490,145))
    for i,(img,head,tail) in enumerate(((x,"Source",f"label: {CLASS[truth]}"),
            (images[first],"Rendering 1",f"prediction: {CLASS[wins[first]]}"),
            (images[second],"Rendering 2",f"prediction: {CLASS[wins[second]]}"),
            (heat,"RGB difference",f"black 0 / white {peak}"))):
        cx=6+i*122
        picture=Image.fromarray(img).resize((256,256),Image.Resampling.NEAREST)
        c.setFillColor(colors.HexColor("#143849"));c.setFont("Helvetica-Bold",9.6);c.drawString(cx,132,head)
        c.drawImage(ImageReader(picture),cx,25,100,100)
        c.setFillColor(colors.HexColor("#283c45"));c.setFont("Helvetica",8.6);c.drawString(cx,10,tail)
    c.showPage();c.save()
    return dict(dataset=dataset,id=source,truth=CLASS[truth],n=len(s),support=len(rows),
                minmargin=float(chosen["smallest_observed_topgap"]),error=float(chosen["logit_lower"]))



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","results","output_pdf"):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(figure(a.inputs,a.results,a.output_pdf))
