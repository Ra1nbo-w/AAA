"""AAA14 offline diagnostic. Run in the server data directory."""
import sys, csv, hashlib
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy import ndimage as nd
def grad(a):
 y=nd.gaussian_filter(a.astype(float)@np.array([.299,.587,.114]),.8)
 g=np.stack([nd.sobel(y,axis=k)/8 for k in (0,1)],axis=-1)
 return np.linalg.norm(g,axis=-1),g
from PIL import Image
def read(r):
 p=Path(r['rel'])
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
 return np.asarray(Image.open(p))
def points(x,m,ref):
 s,g=grad(x)
 u=g/np.maximum(s[:,:,None],1.e-9)
 q=np.indices(s.shape)
 v=u.transpose(2,0,1)
 keep=m&(s>0)&(s>nd.map_coordinates(s,q+v,order=1))&(s>=nd.map_coordinates(s,q-v,order=1))
 if ref:keep&=s>=10
 lab,n=nd.label(keep,np.ones((3,3)))
 ok=np.array([False]+[max(t.stop-t.start for t in box)>=9 for box in nd.find_objects(lab)])
 y,x=np.nonzero(ok[lab])
 return np.column_stack((y,x,u[y,x],s[y,x]))
def match(p,t):
 a=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(t[:,:2]),2,output_type='coo_matrix')
 y,x=a.row,a.col
 valid=np.abs((p[y,2:4]*t[x,2:4]).sum(1))>=np.cos(np.pi/6)
 y,x,d=y[valid],x[valid],a.data[valid]
 out=np.full(len(p),-1)
 used=np.zeros(len(t),bool)
 for i in np.lexsort((x,d,y)):
  if out[y[i]]<0 and not used[x[i]]:
   out[y[i]]=x[i];used[x[i]]=True
 return out
def score(p,t,values):
 order=np.argsort(-values,kind='stable')
 hit=match(p[order],t)>=0
 ap=(hit*hit.cumsum()/np.arange(1,len(hit)+1)).sum()/len(t) if len(t) else np.nan
 k=(values>=10).sum()
 return ap,2*hit[:k].sum()/(k+len(t)) if len(t) else np.nan,k-hit[:k].sum()
def write(name,out):
 with open(name,'x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=out[0])
  w.writeheader();w.writerows(out)
def main():
 rows=list(csv.DictReader(open('inputs.csv',encoding='utf-8-sig')))
 ids=sorted(set(r['id'] for r in rows))
 assert len(ids)==len(set(i.split('_')[0] for i in ids))==40
 raw=[];cache={}
 for i in ids:
  data={r['kind']:read(r) for r in rows if r['id']==i}
  m=data['masks']>0
  assert np.array_equal(data['truth'][~m],data['A'][~m])
  b=np.digitize(nd.distance_transform_edt(m),[4,16,32],right=True)
  p,t=[points(data[k],m,k=='truth') for k in ['A','truth']]
  bp,bt=[b[tuple(z[:,:2].astype(int).T)] for z in (p,t)]
  cache[i]=p,t,bp
  for k in range(4):
   u=p[bp==k];v=t[bt==k]
   u=u[np.argsort(-u[:,4],kind='stable')]
   j=match(u,v);h=j>=0
   ratios=u[h,4]/v[j[h],4]
   ap,f,fp=score(u,v,u[:,4])
   raw.append(dict(id=i,band=k,gt=len(v),pred=len(u),hits=h.sum(),coverage=h.sum()/len(v) if len(v) else np.nan,miss=len(v)-h.sum(),matched_ratio=np.median(ratios) if h.any() else np.nan,all_ratio=ratios.sum()/len(v) if len(v) else np.nan,ap=ap,f=f,fp=fp,area=(m&(b==k)).sum()))
 write('bands.csv',raw)
 test=[]
 for i in ids:
  p,t,bp=cache[i]
  ratios=[]
  for k in range(4):
   x=[r['matched_ratio'] for r in raw if r['id']!=i and r['band']==k and np.isfinite(r['matched_ratio'])]
   ratios.append(np.median(x) if x else 1.)
  gains=np.clip(np.maximum.accumulate(ratios[0]/np.array(ratios)),1,3)
  a,f,n=score(p,t,p[:,4])
  c,g,w=score(p,t,p[:,4]*gains[bp])
  test.append(dict(id=i,ap=a,cal_ap=c,dAP=c-a,F=f,cal_F=g,dF=g-f,fp=n,cal_fp=w,**{'gain'+str(j):x for j,x in enumerate(gains)}))
 write('calibration.csv',test)
import csv,numpy as np
def summary(rows,keys,tag):
 rng=np.random.default_rng(1401)
 groups=[[j for j,r in enumerate(rows) if r['id'].endswith('_'+str(g))] for g in [0,3]]
 assert list(map(len,groups))==[20,20]
 idx=np.column_stack([rng.choice(g,(5000,20)) for g in groups])
 for k in keys:
  v=np.array([float(r[k]) for r in rows])
  lo,hi=np.nanpercentile(np.nanmean(v[idx],1),[2.5,97.5])
  print(tag,k,np.isfinite(v).sum(),*(round(x,6) for x in (np.nanmean(v),lo,hi)))
if __name__=='__main__':
 main()
 bands=list(csv.DictReader(open('bands.csv')))
 for b in '0123':
  rr=[r for r in bands if r['band']==b]
  summary(rr,['coverage','matched_ratio','all_ratio','ap','f','fp'],b)
  print('empty',b,[(r['id'],r['fp']) for r in rr if int(r['gt'])==0])
  if b=='3':
   den=np.array([int(r['gt'])/float(r['area']) for r in rr])
   print('rich',[(k,np.nanmean([float(r[k]) for r,d in zip(rr,den) if d>=np.median(den)])) for k in ['coverage','matched_ratio','all_ratio']])
 summary(list(csv.DictReader(open('calibration.csv'))),['ap','cal_ap','dAP','F','cal_F','dF','fp','cal_fp'],'all')

