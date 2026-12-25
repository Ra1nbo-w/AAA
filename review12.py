"""Review experimental outputs on the same server as audit12.py."""
import audit12 as a
from audit12 import np,nd,sys,img,ids,sha,json,csv,sheet,show
P=json.load(open('pairs.json'))
assert sha('pairs.json')=='161e9dd8712d2a6210be237dd0ccc543648fe3ff254e9859a9e7dc837d243e7e'
rng=np.random.default_rng(321058)
names={i:list(rng.permutation(list('ABL'))) for i in ids}
if sys.argv[1]=='review':
 # lock the display mapping, do not open until ratings saved
 with open('key.json','x') as f:json.dump(names,f)
 ims=[]
 for i in ids:
  if not P[i]:continue
  for k in ['truth']+names[i]:
   ims.append(show(i,img(i,k),P[i]))
 for j in range(0,len(ims),32):sheet(ims[j:j+32],f'b{j//32}.png',4,246)
def features(a0,mask):
 s,g=a.grad(a0)
 e=(s>=10)&(s==nd.maximum_filter(s,3))&mask
 d,ix=nd.distance_transform_edt(~e,return_indices=True)
 if not e.any():d[:]=np.inf
 return s,g,e,d,ix
if sys.argv[1]=='metrics':
 out=[]
 for i in ids:
  m=img(i,'masks')>0
  dep=nd.distance_transform_edt(m)
  truth=img(i,'truth')
  s,g,e,d,ix=features(truth,m)
  for k in 'ABHVMNL':
   x=img(i,k)
   z,h,f,b,jx=features(x,m)
   assert np.array_equal(x[~m],truth[~m])
   for lo,hi in [(0,4),(4,16),(16,32),(32,1000)]:
    t=(dep>lo)&(dep<=hi)
    yes=t&e&(b<=2)
    n=int((e&t).sum());p=int((f&t).sum())
    r=yes.sum();q=(t&f&(d<=2)).sum()
    dot=(g[yes]*h[tuple(jx[:,yes])]).sum(-1)
    orient=np.abs(dot)/(s[yes]*z[tuple(jx[:,yes])])
    out.append([i,k,lo,n,p,r,q,orient.sum(),np.mean(z[t])])
 with open('metrics.csv','x') as stream:
  w=csv.writer(stream);w.writerow('id arm lower gt pred hitsGT hitsPred cosSum gradient'.split());w.writerows(out)
 for lo in [0,4,16,32]:
  for k in 'ABHVMNL':
   v=np.array([u[3:] for u in out if u[1]==k and u[2]==lo])
   n,p,r,q,c,z=v.sum(0)
   print(lo,k,*np.round([r/n,q/p,2*r*q/(r*p+q*n),c/r,z/40],4))
