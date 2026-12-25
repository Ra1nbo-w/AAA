"""Save RGB outputs for sensitivity analysis, absolute AP equivalence margin 0.01."""
from audit14 import *
import torch,subprocess
def temp():
 t=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True)
 return max(map(int,t.split()))
def inputs(a,m,rng):
 a=a.astype(float)/255
 d=nd.distance_transform_edt(~m)
 ring=(d>=2)&(d<=16)
 blur=lambda v:nd.gaussian_filter(v,(2,2,0))
 z=blur(a)/np.maximum(blur((~m)[:,:,None].astype(float)),1e-8)
 b=a[ring]
 e=z[ring]-b
 e-=e.mean(0)
 def change(v,g):return np.clip(b+g*v,0,1)-b
 perm=rng.permutation(e)
 goal=min(np.linalg.norm(change(e,1)),np.linalg.norm(change(perm,4)))
 for v in [e,perm]:
  lo,hi=0,4
  for _ in range(28):
   mid=(lo+hi)/2
   if np.linalg.norm(change(v,mid))<goal:lo=mid
   else:hi=mid
  out=a.copy()
  out[ring]+=change(v,hi)
  yield out,np.linalg.norm(out-a)
def evaluate():
 torch.manual_seed(1402)
 torch.backends.cudnn.benchmark=False
 weight=Path('../../MDER/weights/big-lama.pt')
 assert hashlib.sha256(weight.read_bytes()).hexdigest()=='344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9'
 assert temp()<73
 model=torch.jit.load(str(weight),map_location='cuda').eval()
 rows=list(csv.DictReader(open('inputs.csv',encoding='utf-8-sig')))
 out=[]
 folder=Path('../15/rgb')
 folder.mkdir()
 for i in sorted(set(r['id'] for r in rows)):
  tmax=temp()
  if tmax>=73:raise RuntimeError('temperature pause')
  data={r['kind']:read(r) for r in rows if r['id']==i}
  m=data['masks']>0
  a=data['damaged']
  assert not a[m].any()
  dep=nd.distance_transform_edt(m)
  gt=points(data['truth'],m,True)
  mask=torch.tensor(m,device='cuda',dtype=torch.float32)[None,None]
  rng=np.random.default_rng(1402+int(i.split('_')[0]))
  scores={}
  energies=[]
  for tag,(x,en) in zip('BSC',[(a/255.,0),*inputs(a,m,rng)]):
   with torch.no_grad():
    y=model(torch.tensor(x,device='cuda',dtype=torch.float32).permute(2,0,1)[None],mask)
    y=y[0].permute(1,2,0).cpu().numpy()
   assert np.isfinite(y).all()
   rgb=a.copy()
   rgb[m]=np.rint(y[m].clip(0,1)*255).astype('uint8')
   if tag=='B':drift=np.abs(rgb[m].astype(float)-data['A'][m]).mean()
   path=folder/(i+tag+'.png')
   Image.fromarray(rgb).save(path)
   print(path,hashlib.sha256(path.read_bytes()).hexdigest())
   energies.append(en)
   pts=points(rgb,m,False)
   for name,lo,hi in [('near',0,16),('mid',16,32),('core',32,1000)]:
    def band(q):
     z=dep[tuple(q[:,:2].astype(int).T)]
     return q[(z>lo)&(z<=hi)]
    v=band(pts)
    scores[name,tag]=score(v,band(gt),v[:,4])[0]
  assert np.isclose(energies[1],energies[2],atol=1e-5)
  for name in ['near','mid','core']:
   b,s,c=[scores[name,k] for k in 'BSC']
   out.append(dict(id=i,band=name,base=b,smooth=s,control=c,S_C=s-c,S_B=s-b,C_B=c-b,mae=drift,energyS=energies[1],energyC=energies[2],temp=tmax))
  print(i,drift,tmax,flush=True)
 write('../15/replay.csv',out)
 for name in ['near','mid','core']:
  summary([r for r in out if r['band']==name],['base','smooth','control','S_C','S_B','C_B'],name)
 print('peakMiB',torch.cuda.max_memory_allocated()/1048576)
if __name__=='__main__':evaluate()
