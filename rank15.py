"""Leave-one-image-out ranking diagnostic. Run from 14 with PYTHONPATH=."""
from audit14 import *
from scipy.special import expit
from probe14 import temp
root=Path('../15')
def labels(p,t):
    a=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(t[:,:2]),2,output_type='coo_matrix')
    r,c=a.row,a.col
    y=np.zeros(len(p))
    used=set()
    good=np.abs((p[r,2:4]*t[c,2:4]).sum(1))>=np.cos(np.pi/6)
    for k in np.lexsort((c,r,a.data)):
        if good[k] and not y[r[k]] and c[k] not in used:
            y[r[k]]=1
            used.add(c[k])
    return y

def response(p,rgb):
    s,g=grad(rgb)
    y,x=p[:,:2].astype(int).T
    peak=np.zeros(len(x))
    for dy,dx in np.ndindex(5,5):
        dy-=2
        dx-=2
        if dy*dy+dx*dx>4: continue
        ix=((y+dy).clip(0,s.shape[0]-1),(x+dx).clip(0,s.shape[1]-1))
        ok=np.abs((p[:,2:4]*g[ix]).sum(1))>=np.cos(np.pi/6)*s[ix]
        peak=np.maximum(peak,s[ix]*ok)
    return p[:,4]-peak,p[:,4]-s[y,x]

def fit(X,y,Z):
    mu=X.mean(0)
    sd=X.std(0).clip(1e-8)
    A=np.c_[np.ones(len(X)),(X-mu)/sd]
    w=np.zeros(A.shape[1])
    reg=np.diag([0.]+[1.]*X.shape[1])
    for _ in range(40):
        q=expit(A@w)
        h=A.T@((q*(1-q))[:,None]*A)+reg
        step=np.linalg.solve(h,A.T@(q-y)+reg@w)
        w-=step
        if abs(step).max()<1e-7: break
    else: raise RuntimeError('fit')
    return ((Z-mu)/sd)@w[1:]+w[0]

def evaluate(p,t,rank,k):
    hit=match(p[np.argsort(-rank,kind='stable')],t)>=0
    ap=(hit*hit.cumsum()/np.arange(1,len(hit)+1)).sum()/len(t) if len(t) else np.nan
    return ap,k-hit[:k].sum()

rows=list(csv.DictReader(open('inputs.csv',encoding='utf-8-sig')))
ids=sorted({r['id'] for r in rows})
assert len({i.split('_')[0] for i in ids})==len(ids)==40
old=list(csv.DictReader(open('probe.csv')))
new=list(csv.DictReader(open(root/'replay.csv')))
assert len(old)==len(new)==120
diff=[]
for a,b in zip(old,new):
    assert (a['id'],a['band'])==(b['id'],b['band'])
    for key in ['base','smooth','control']:
        x,y=float(a[key]),float(b[key])
        assert np.isnan(x)==np.isnan(y)
        if np.isfinite(x): diff.append(abs(x-y))
print('max replay deviation',max(diff))
rng=np.random.default_rng(1501)
truth={i:read(next(r for r in rows if r['id']==i and r['kind']=='truth')) for i in ids}
cache={}
for j,i in enumerate(ids):
    assert temp()<73
    m=read(next(r for r in rows if r['id']==i and r['kind']=='masks'))>0
    d=nd.distance_transform_edt(m)
    B,S,C=[np.asarray(Image.open(root/'rgb'/(i+z+'.png'))) for z in 'BSC']
    p=points(B,m,False)
    t=points(truth[i],m,True)
    null=points(truth[ids[(j+1)%40]],m,True)
    s,s0=response(p,S)
    c,c0=response(p,C)
    def depth(a): return d[tuple(a[:,:2].astype(int).T)]
    X=np.column_stack([p[:,4],depth(p),s,c,s0,c0])
    for band,lo,hi in [('mid',16,32),('core',32,np.inf)]:
        def keep(a): return (depth(a)>lo)&(depth(a)<=hi)
        P,T,N=[a[keep(a)] for a in (p,t,null)]
        Z=X[keep(p)]
        ix=rng.choice(len(P),min(len(P),2000),replace=False)
        cache[i,band]=P,T,N,Z,np.c_[Z[ix],labels(P,T)[ix]]
    print('features',i)

models=dict(D=[0,1],S=[0,1,2],C=[0,1,3],joint=[0,1,2,3],S0=[0,1,4],C0=[0,1,5])
out=[]
for band in ['mid','core']:
    batch=[]
    for j,i in enumerate(ids):
        if j%5==0: assert temp()<73
        p,t,n,z,_=cache[i,band]
        train=np.vstack([cache[h,band][-1] for h in ids if h!=i])
        k=int((p[:,4]>=10).sum())
        r=dict(id=i,band=band,k=k,ref=len(t),pred=len(p),other=ids[(j+1)%40])
        ranks={'raw':p[:,4]}
        for name,cols in models.items():
            ranks[name]=fit(train[:,cols],train[:,-1],z[:,cols])
        for name,rank in ranks.items():
            r[name],r[name+'fp']=evaluate(p,t,rank,k)
            r[name+'null']=evaluate(p,n,rank,k)[0]
        for name in ['C','D','raw']:
            r['vs'+name]=r['S']-r[name]
            r['net'+name]=r['vs'+name]-r['Snull']+r[name+'null']
        batch.append(r)
    out.extend(batch)
    summary(batch,list(ranks)+['vsD','vsC','vsraw','netD','netC'],band)
    print(band,'budget',sum(x['k'] for x in batch))
    for name in ranks:
        print(band,name,'fp',sum(x[name+'fp'] for x in batch))
write(root/'results.csv',out)
