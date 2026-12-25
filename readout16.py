from cpu16 import *
from audit14 import grad,points,write,summary,nd
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
root=Path('../16')
assert 'verified 40' in (root/'cpu16.log').read_text()
model=torch.jit.load('../../MDER/weights/big-lama.pt',map_location='cpu').eval()
probe=feature_graph(model)
torch._C._set_graph_executor_optimize(False)
rows=list(csv.DictReader(open('inputs.csv',encoding='utf-8-sig')))
ids=sorted({r['id'] for r in rows})
samples={}
rng=np.random.default_rng(1601)
def target(a,m):
    t=points(a,m,True)
    y=np.zeros_like(m)
    y[tuple(t[:,:2].astype(int).T)]=True
    return y
truth={r['id']:read(r) for r in rows if r['kind']=='truth'}
with torch.inference_mode():
    for j,i in enumerate(ids):
        assert temp()<73
        data={r['kind']:read(r) for r in rows if r['id']==i}
        m=data['masks']>0
        d=nd.distance_transform_edt(m)
        x=torch.tensor(data['damaged']/255.,dtype=torch.float32).permute(2,0,1)[None]
        mask=torch.tensor(m,dtype=torch.float32)[None,None]
        o,f,w,c=probe(model._c,x,mask)
        assert f.shape==(1,64,518,518) and ((c.sigmoid()-o)*mask).abs().max()<1e-6
        f=f[0,:,3:-3,3:-3].permute(1,2,0).numpy()
        a=o[0].permute(1,2,0).numpy()*255
        g,_=grad(a)
        rgb=np.lib.stride_tricks.sliding_window_view(np.pad(g,3,mode='reflect'),(7,7))
        y=target(truth[i],m)
        other=target(truth[ids[(j+1)%40]],m)
        dy,dx=np.gradient(d)
        for band,lo,hi in [('core',32,np.inf),('mid',16,32)]:
            keep=(d>lo)&(d<=hi)
            u,v=np.where(keep)
            z=np.column_stack([d[u,v],dy[u,v],dx[u,v],u,v,g[u,v],rgb[u,v].reshape(len(u),49)])
            shifted=np.minimum(v+8,m.shape[1]-1)
            valid=(v+8<m.shape[1])&keep[u,shifted]
            samples[i,band]=(np.c_[z,f[u,v]],y[u,v],other[u,v],valid,y[u,shifted],rng.choice(len(u),min(1500,len(u)),replace=False))
        print(i,flush=True)

def ap(y,s):
    if not y.any(): return np.nan
    hit=y[np.argsort(-s,kind='stable')]
    return (hit.cumsum()[hit]/(np.flatnonzero(hit)+1)).sum()/hit.sum()
out=[]
for band in ['core','mid']:
    batch=[]
    for i in ids:
        assert temp()<73
        test,y,other,valid,shift,_=samples[i,band]
        tr=np.vstack([np.c_[a[ix],b[ix]] for h in ids if h!=i for a,b,_,_,_,ix in [samples[h,band]]])
        X=tr[:,:-1]
        mu=X.mean(0)
        sd=X.std(0).clip(1e-7)
        X=(X-mu)/sd
        Z=(test-mu)/sd
        gram=X.T@X
        rhs=X.T@tr[:,-1]
        res=dict(id=i,band=band,n=len(y),gt=y.sum())
        for tag in ['base','aug']:
            scores=[]
            for seed in (1601,1602,1603):
                n=55 if tag=='base' else X.shape[1]
                P=np.zeros((X.shape[1],38))
                P[:6,:6]=np.eye(6)
                P[6:n,6:]=np.linalg.qr(np.random.default_rng(seed).normal(size=(n-6,32)))[0]
                beta=P@np.linalg.solve(P.T@gram@P+10*np.eye(38),P.T@rhs)
                scores.append(Z@beta)
                res[tag+str(seed)]=ap(y,scores[-1])
            s=np.mean(scores,axis=0)
            res[tag]=ap(y,s)
            res[tag+'shift']=ap(y[valid],s[valid])
            res[tag+'offset']=ap(shift[valid],s[valid])
            res[tag+'other']=ap(other,s)
        res['delta']=res['aug']-res['base']
        res['net']=res['augshift']-res['baseshift']-res['augoffset']+res['baseoffset']
        res['cross']=res['delta']-res['augother']+res['baseother']
        batch.append(res)
    summary(batch,['base','aug','delta','net','cross'],band)
    out.extend(batch)
write(root/'scores.csv',out)
