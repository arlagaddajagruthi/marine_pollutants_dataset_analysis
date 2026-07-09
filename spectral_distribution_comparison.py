"""See conversation for description."""


import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
import rasterio

MARIDA_ROOT = r"C:\Users\Jagruthi\Downloads\MARIDA"
MADOS_ROOT = r"C:\Users\Jagruthi\Downloads\MADOS"

OUTPUT_DIR = "spectral_distribution_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BANDS=[("B1","442"),("B2","492"),("B3","559"),("B4","665"),("B5","704"),("B6","739"),("B7","780"),("B8","833"),("B8A","864"),("B11","1610"),("B12","2186")]
MADOS_RES={"442":"60","492":"10","559":"10","665":"10","704":"20","739":"20","780":"20","833":"10","864":"20","1610":"20","2186":"20"}
N_PATCHES=100
PIXELS_PER_PATCH=5000
random.seed(42)
np.random.seed(42)

def sample_pixels(arr):
    arr=arr.astype(np.float32)
    arr=arr[arr>0]
    if arr.size==0:
        return np.array([])
    if arr.size>PIXELS_PER_PATCH:
        arr=np.random.choice(arr,PIXELS_PER_PATCH,replace=False)
    return arr

def read_marida_band(w):
    files=glob.glob(os.path.join(MARIDA_ROOT,"**",f"*_{w}.tif"),recursive=True)
    random.shuffle(files)
    vals=[]
    for f in files[:N_PATCHES]:
        try:
            with rasterio.open(f) as src:
                vals.extend(sample_pixels(src.read(1)))
        except:
            pass
    return np.array(vals)

def read_mados_band(w):
    files=glob.glob(os.path.join(MADOS_ROOT,"Scene_*",MADOS_RES[w],f"*rhorc_{w}_*.tif"))
    random.shuffle(files)
    vals=[]
    for f in files[:N_PATCHES]:
        try:
            with rasterio.open(f) as src:
                vals.extend(sample_pixels(src.read(1)))
        except:
            pass
    return np.array(vals)

for band,w in BANDS:
    print("Processing",band)
    marida=read_marida_band(w)
    mados=read_mados_band(w)
    if marida.size==0 or mados.size==0:
        continue
    plt.figure(figsize=(8,5))
    plt.hist(marida,bins=80,density=True,alpha=0.5,label="MARIDA")
    plt.hist(mados,bins=80,density=True,alpha=0.5,label="MADOS")
    plt.xlabel("Reflectance")
    plt.ylabel("Density")
    plt.title(f"{band} ({w} nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR,f"{band}_distribution.png"),dpi=300)
    plt.close()

print("Done.")
