import csv,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
p=Path("cellflux_jump/evaluation_design/raw_site_check")
a=np.asarray(Image.open(p/"raw/r09c17f01p01-ch5sk1fk1fl1.tiff"))
rows=list(csv.DictReader((p/"site_cell_centers.csv").open()))
fig,axes=plt.subplots(1,2,figsize=(12,6))
lo,hi=np.percentile(a,[1,99.5])
for ax,t in zip(axes,["Cells","Nuclei"]):
    ax.imshow(a,cmap="gray",vmin=lo,vmax=hi)
    for r in rows:
        if r["object_type"]!=t:continue
        x,y=float(r["center_x"]),float(r["center_y"])
        ok=r["geometric_256_margin_pass"]=="True"
        ax.scatter(x,y,s=45,facecolors="none",edgecolors="lime" if ok else "orange")
        ax.text(x+9,y,str(r["object_number"]),color="cyan",fontsize=10)
        if ok:ax.add_patch(Rectangle((x-128,y-128),256,256,fill=False,color="lime",lw=.8))
    ax.set_title(t+" centers on raw DNA channel")
    ax.set_xlim(-.5,1079.5);ax.set_ylim(1079.5,-.5)
fig.suptitle("BR00117011 / I17 / site 1 | green: 256-pixel margin pass")
fig.tight_layout();fig.savefig(p/"coordinate_overlay.png",dpi=150);plt.close(fig)
print("OVERLAY_SAVED")
