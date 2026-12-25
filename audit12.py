from pathlib import Path
import numpy as np, csv, hashlib, socket, sys, json
import scipy.ndimage as nd
from PIL import Image, ImageDraw
if socket.gethostname().split('.')[0]!='tjv100': raise RuntimeError('TJ-V100 only')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if sha('inputs.csv')!='51b2e915a74ce57e0892b0497cb09b3e774aa1855e820f309eb73ac0b93c592f':raise ValueError('manifest')
rows=list(csv.DictReader(open('inputs.csv',encoding='utf-8-sig')))
ids=sorted(set(r['id'] for r in rows))
def img(i,k):
 r=next(r for r in rows if r['id']==i and r['kind']==k)
 if sha(r['rel'])!=r['sha256']:raise ValueError(i)
 return np.array(Image.open(r['rel']))
def grad(a):
 y=nd.gaussian_filter(a.astype(float)@np.array([.299,.587,.114]),.8)
 g=np.stack([nd.sobel(y,axis=k)/8 for k in (0,1)],axis=-1)
 return np.linalg.norm(g,axis=-1),g
def candidates(a,m):
 d=nd.distance_transform_edt(~m)
 s,g=grad(a)
 # Only sample exterior pixels whose finite gradient support avoids hole.
 pts=np.argwhere((d>=5)&(d<=9)&(s>=10)&(s==nd.maximum_filter(s,3)))
 ends=[]
 for p in sorted(pts,key=lambda p:-s[tuple(p)]):
  v=g[tuple(p)][::-1]*[1,-1]/s[tuple(p)]
  for t in (v,-v):
   z=np.rint(p+np.arange(1,17)[:,None]*t).astype(int)
   z=z[((z>=0)&(z<512)).all(1)]
   q=z[m[tuple(z.T)]]
   if not len(q):continue
   x=q[0]
   if any(np.linalg.norm(x-e[0])<7 for e in ends):continue
   b=np.rint(p-np.arange(10)[:,None]*t).astype(int)
   if b.min()<0 or b.max()>511 or min(d[tuple(b.T)])<5:continue
   if np.count_nonzero(s[tuple(b.T)]>=6)<6:continue
   ends.append((x,t,s[tuple(p)]))
 pairs=[]
 for j,(x,t,h) in enumerate(ends):
  for y,u,k in ends[j+1:]:
   l=np.linalg.norm(y-x)
   if l<32:continue
   v=(y-x)/l
   if min(t@v,-u@v)<np.cos(np.deg2rad(25)) or -u@t<np.cos(np.deg2rad(35)):continue
   if m[tuple(np.rint(np.linspace(x,y,int(l))).astype(int).T)].mean()<.95:continue
   score=(t@v-u@v-u@t)+.1*np.log(min(h,k))-.0003*l
   pairs.append((score,x,y))
 keep=[]
 for _,x,y in sorted(pairs,key=lambda r:-r[0]):
  if any(np.linalg.norm(z-w)<12 for z in (x,y) for pair in keep for w in pair):continue
  keep.append([x,y])
  if len(keep)==3:break
 return np.array(keep).tolist()
def show(i,a,pairs):
 im=Image.fromarray(a); d=ImageDraw.Draw(im)
 for n,pair in enumerate(pairs):
  for y,x in pair:
   c=['red','cyan','yellow'][n]
   d.ellipse((x-7,y-7,x+7,y+7),outline=c,width=2)
   d.text((min(501,x+6),max(0,y-14)),str(n+1),fill=c,stroke_width=1,stroke_fill='black')
 d.text((5,5),i,fill='white',stroke_width=2,stroke_fill='black')
 return im
def sheet(ims,name,cols=4,w=320):
 out=Image.new('RGB',(cols*w,((len(ims)+cols-1)//cols)*w))
 for j,a in enumerate(ims):out.paste(a.resize((w,w)),((j%cols)*w,(j//cols)*w))
 out.save(name)
if sys.argv[1]=='pair':
 P={};ims=[]
 for i in ids:
  a=img(i,'damaged');m=img(i,'masks')>0
  P[i]=candidates(a,m)
  if P[i]:ims.append(show(i,a,P[i]))
 with open('pairs.json','x') as f:json.dump(P,f)
 for j in range(0,len(ims),12):sheet(ims[j:j+12],f'p{j//12}.png')
 print(len(ims),sum(map(len,P.values())),sha('pairs.json'))

