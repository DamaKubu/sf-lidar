import json, sys
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.signal import fftconvolve
from settings import DATA_DIR
W = f"{DATA_DIR}/out/drone_traffic/"
LAT0=37.76; LON0=-122.44; R=6371000.0
def to_m(c):
    c=np.asarray(c); return np.c_[np.radians(c[:,0]-LON0)*R*np.cos(np.radians(LAT0)), np.radians(c[:,1]-LAT0)*R]
g=json.load(open(W+'georef.json')); Rm=np.array(g['R']); t=np.array(g['t'])
sm=np.load(W+'street_mask.npz'); key=sys.argv[1] if len(sys.argv)>1 else 'low'
mask=sm[key]; cell=float(sm['cell']); ext=sm['extent']
data=json.load(open(f"{DATA_DIR}/out/citywide/raw/streets/data.geojson"))
best=None
for dth in np.arange(-1.5,1.51,0.25):
    a=np.radians(dth); Rd=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    Rt=Rm@Rd
    city=np.zeros(mask.shape,bool)
    for f in data['features']:
        gmt=f['geometry']
        if not gmt or gmt['type']!='LineString': continue
        loc=(to_m(gmt['coordinates'])-t)@Rt
        for p,q in zip(loc[:-1],loc[1:]):
            n=int(np.linalg.norm(q-p)/0.5)+2
            pts=p+(q-p)*np.linspace(0,1,n)[:,None]
            c=np.floor((pts[:,0]-ext[0])/cell).astype(int); r=np.floor((pts[:,1]-ext[2])/cell).astype(int)
            ok=(c>=0)&(r>=0)&(c<mask.shape[1])&(r<mask.shape[0]); city[r[ok],c[ok]]=True
    city=binary_dilation(city,iterations=4).astype(np.float32)
    m=mask.astype(np.float32); m=m-m.mean()
    S=40
    score=fftconvolve(m, city[::-1,::-1], mode='same')
    cy,cx=np.array(score.shape)//2
    win=score[cy-S:cy+S+1, cx-S:cx+S+1]
    k=np.unravel_index(np.argmax(win),win.shape)
    val=win[k]; shift=(k[1]-S, k[0]-S)
    print(dth, val, shift, flush=True)
    if best is None or val>best[0]: best=(val,dth,shift)
print('best',best)
