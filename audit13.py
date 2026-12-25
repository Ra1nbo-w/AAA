"""Run from the frozen experiment 12 input directory. CPU only."""
import sys, csv, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,'code')
from audit12 import ids,img,grad,sha,rows

dest=Path('../13')
arms='ALVBHMN'
def nms(x):
 s,g=grad(x)
 u=g/np.maximum(s[:,:,None],1e-9)
 q=np.indices(s.shape)
 v=u.transpose(2,0,1)
 keep=(s>0)&(s>nd.map_coordinates(s,q+v,order=1))&(s>=nd.map_coordinates(s,q-v,order=1))
 return np.where(keep,s,0).astype('f'),u.astype('f')

def points(data,mask,long,gt=False):
 s,u=data
 lab,n=nd.label(mask&(s>=10 if gt else s>0),np.ones((3,3)))
 y,x=np.nonzero(lab)
 z=lab[y,x]
 size=np.bincount(z,minlength=n+1)
 good=np.ones(n+1,bool)
 if long:
  good[1:]=[max(t.stop-t.start for t in box)>=9 for box in nd.find_objects(lab)]
 mean=np.bincount(z,s[y,x],minlength=n+1)/np.maximum(size,1)
 ix=np.flatnonzero(good[z])
 ix=ix[np.lexsort((z[ix],-mean[z[ix]]))]
 return np.column_stack((y[ix],x[ix],u[y[ix],x[ix]],s[y[ix],x[ix]],z[ix]))

def budget(p,n):
 if len(p)<=n:return p
 ends=np.r_[0,np.flatnonzero(np.diff(p[:,5]))+1,len(p)]
 return p[:ends[np.argmin(abs(ends-n))]]

def edges(p,t):
 if not len(p) or not len(t):return np.empty((0,3))
 m=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(t[:,:2]),2,output_type='coo_matrix')
 a,b=m.row,m.col
 c=abs((p[a,2:4]*t[b,2:4]).sum(1))
 return np.column_stack((a,b,c))
def score(p,t,angle=True):
 m=edges(p,t)
 if angle:m=m[m[:,2]>=np.cos(np.pi/6)]
 if not len(m):return 0.
 a,b=m[:,:2].astype(int).T
 graph=csr_matrix((np.ones(len(a)),(a,b)),shape=(len(p),len(t)))
 hits=(maximum_bipartite_matching(graph,perm_type='column')>=0).sum()
 return 2*hits/(len(p)+len(t))
def ap(p,t):
 # Ranked one-to-one matching. Prefer nearest eligible unclaimed reference.
 if not len(p) or not len(t):return 0.
 m=edges(p,t)
 a,b=m[m[:,2]>=np.cos(np.pi/6),:2].astype(int).T
 dist=((p[a,:2]-t[b,:2])**2).sum(1)
 rank=np.argsort(np.argsort(-p[:,4],kind='stable'))
 taken=np.zeros(len(t),bool)
 hit=np.zeros(len(p))
 for j in np.lexsort((b,dist,rank[a])):
  r=rank[a[j]]
  if not hit[r] and not taken[b[j]]:
   taken[b[j]]=True
   hit[r]=1
 return (hit*hit.cumsum()/np.arange(1,len(hit)+1)).sum()/len(t)

def shift(p,t,mask):
 vals=[]
 for y,x in [(12,0),(-12,0),(0,12),(0,-12)]:
  ok=mask&np.roll(mask,(-y,-x),(0,1))
  overlap=ok.sum()/mask.sum()
  if overlap<.5:continue
  q=p[ok[tuple(p[:,:2].astype(int).T)]].copy()
  target=t[np.roll(ok,(y,x),(0,1))[tuple(t[:,:2].astype(int).T)]]
  direct=score(q,t[ok[tuple(t[:,:2].astype(int).T)]])
  q[:,:2]+=[y,x]
  vals.append([overlap,direct-score(q,target)])
 return np.mean(vals,0) if vals else [np.nan,np.nan]

def run(i):
 m=img(i,'masks')>0
 d=nd.distance_transform_edt(m)
 records=[]
 pred={k:nms(img(i,k)) for k in arms}
 for band,mask in [('core',d>32),('mid',(d>16)&(d<=32))]:
  area=int(mask.sum())
  assert area
  t=points(ref[i],mask,True,True)
  nulls=[points(ref[j],mask,True,True) for j in ids if j!=i] if band=='core' else []
  for k in arms:
   for long in [True,False]:
    p=points(pred[k],mask,long)
    av=ap(p,t)
    for pct in [5,10]:
     limit=round(area*pct/100)
     q=budget(p,limit)
     f=score(q,t)
     z=np.nan
     ov=delta=ratio=np.nan
     if band=='core' and long and k in 'AL':
      z=np.mean([score(q,h) for h in nulls])
      ratio=np.mean([len(h) for h in nulls])/max(1,len(t))
      ov,delta=shift(q,t,mask)
     records.append(dict(id=i,arm=k,band=band,long=int(long),pct=pct,area=area,gt=len(t),available=len(p),used=len(q),short=int(len(p)<limit),density=len(q)/area,F=f,free=score(q,t,False),AP=av,null=z,net=f-z,ratio=ratio,overlap=ov,shift=delta))
 print(i,flush=True)
 return records

def save(name,lines):
 with (dest/name).open('x') as f:
  w=csv.DictWriter(f,fieldnames=lines[0])
  w.writeheader()
  w.writerows(lines)

if __name__=='__main__':
 assert len(ids)==40 and all(sha(r['rel'])==r['sha256'] for r in rows)
 unit=np.array([[10.,10.,1.,0.,10.,1.]])
 assert score(np.vstack([unit,unit]),unit)==2/3
 assert score(unit,unit[:,[0,1,3,2,4,5]])==0 and ap(unit,unit)==1
 ref={i:nms(img(i,'truth')) for i in ids}
 with mp.get_context('fork').Pool(4) as pool:
  table=sum(pool.map(run,ids,chunksize=1),[])
 assert len(table)==2240
 save('cases.csv',table)
 rng=np.random.default_rng(20261225)
 ix=np.hstack([rng.choice([n for n,i in enumerate(ids) if i.endswith(k)],(5000,20)) for k in ['_0','_3']])
 stats=[]
 for band in ('core','mid'):
  for long in (1,0):
   for pct in (5,10):
    cuts={k:[r for r in table if (r['band'],r['long'],r['pct'],r['arm'])==(band,long,pct,k)] for k in arms}
    for key in ['F','AP','free','density','short','net','null','shift','overlap','ratio']:
     v={k:np.array([r[key] for r in cuts[k]],float) for k in arms}
     for lab in list(arms)+['LA','VA','LV','BA','HA']:
      z=v[lab[0]] if len(lab)==1 else v[lab[0]]-v[lab[1]]
      if not np.isfinite(z).any():continue
      lo,hi=np.nanpercentile(np.nanmean(z[ix],1),[2.5,97.5])
      stats.append(dict(band=band,long=long,pct=pct,measure=key,contrast=lab,mean=np.nanmean(z),lower=lo,upper=hi,n=np.isfinite(z).sum(),positive=(z>0).sum()))
      if band=='core' and long and lab=='LA' and key in ('F','net','shift','AP'):print(pct,key,np.mean(z),lo,hi)
 save('summary.csv',stats)
 print('done')

