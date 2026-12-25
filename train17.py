"""Paired generator fine tuning. Run from 14 with PYTHONPATH=."""
from audit14 import *
from probe14 import temp
import torch, yaml, lpips
import torch.nn.functional as F
root=Path('../17')
assets=Path('../../MDER')
w=assets/'weights'
source=assets/'vendor/lama'
sys.path.insert(0,str(source.resolve()))
from saicinpainting.training.modules.ffc import FFCResNetGenerator
torch.manual_seed(1701)
torch.backends.cudnn.benchmark=False
assert temp()<73
def dataset(folder):
    rows=list(csv.DictReader(open(folder/'inputs.csv',encoding='utf-8-sig')))
    out={}
    for r in rows:
        if r['kind'] in ('truth','masks'):
            out.setdefault(r['id'],{})[r['kind']]=read(dict(r,rel=str(folder/r['rel'])))
    assert len(out)==40
    return out
train=dataset(Path('../12'))
test=dataset(Path('.'))
assert len({k.split('_')[0] for k in [*train,*test]})==80
assert len({hashlib.sha256(v['truth'].tobytes()).hexdigest() for v in [*train.values(),*test.values()]})==80
print('80 distinct originals')
assert hashlib.sha256((w/'big-lama.pt').read_bytes()).hexdigest()=='344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9'
jit=torch.jit.load(str(w/'big-lama.pt'),map_location='cpu').eval()
cfg=yaml.safe_load((source/'configs/training/big-lama.yaml').read_text())['generator']
cfg.pop('kind')
down=cfg['downsample_conv_kwargs']
down['ratio_gin']=down['ratio_gout']=cfg['init_conv_kwargs']['ratio_gout']
res=cfg['resnet_conv_kwargs']
res['ratio_gout']=res['ratio_gin']
g=FFCResNetGenerator(**cfg)
state=jit.generator.state_dict()
g.load_state_dict(state,strict=True)
g=g.cuda().eval().requires_grad_(True)
assert (w/'checkpoints/alexnet-owt-7be5be79.pth').exists()
torch.hub.set_dir(str(w.resolve()))
lp=lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
def example(v):
    m=v['masks']>0
    d=nd.distance_transform_edt(m)
    t=torch.tensor(v['truth'],device='cuda',dtype=torch.float32).permute(2,0,1)[None]/255
    z=torch.tensor(d,device='cuda',dtype=torch.float32)[None,None]
    return t,z,m,d
def predict(t,z):
    a=(z>0).float()
    return g(torch.cat([t*(1-a),a],1))*a+t*(1-a)
def loss(y,t,z,deep):
    e=y-t
    a=(z>0).float()
    b=a*(1+deep*((z-16)/16).clamp(0,1))
    value=(e.abs()*a).sum()/(3*a.sum())
    for scale in (1,2,4):
        u=F.avg_pool2d(e,scale)
        v=F.avg_pool2d(b,scale)
        for axis in (2,3):
            h=u.diff(dim=axis).abs()
            q=v.narrow(axis,0,h.shape[axis])
            value=value+0.1*(h*q).sum()/(3*q.sum())
    return value
order=np.random.default_rng(1701).permutation(sorted(train)).tolist()
with torch.no_grad():
    t,z,m,d=example(train[order[0]])
    a=(z>0).float()
    ref=jit((t*(1-a)).cpu(),a.cpu()).cuda()
    drift=((predict(t,z)-ref)*a).abs().mean().item()
    print('initial MAE',drift,'parameters',sum(p.numel() for p in g.parameters()))
    assert drift<0.001
budgets={}
out={i:dict(id=i) for i in sorted(test)}
for arm in ['orig','uniform','depth']:
    g.load_state_dict(state,strict=True)
    torch.manual_seed(1701)
    if arm!='orig':
        opt=torch.optim.Adam(g.parameters(),lr=1e-6)
        for step,i in enumerate(order):
            heat=temp()
            assert heat<73
            t,z,m,d=example(train[i])
            opt.zero_grad(set_to_none=True)
            l=loss(predict(t,z),t,z,int(arm=='depth'))
            l.backward()
            norm=torch.nn.utils.clip_grad_norm_(g.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            print(arm,step,i,l.item(),norm.item(),heat)
        opt.zero_grad(set_to_none=True)
        del opt
        torch.save(g.state_dict(),root/(arm+'.pt'))
    with torch.no_grad():
        for i in sorted(test):
            assert temp()<73
            t,z,m,d=example(test[i])
            y=predict(t,z).clamp(0,1)
            assert torch.isfinite(y).all()
            yy,xx=np.where(m)
            side=min(512,int(np.ceil(1.5*max(np.ptp(yy)+1,np.ptp(xx)+1))))
            def crop(u):
                start=int(np.clip((u.max()+u.min()+1-side)//2,0,512-side))
                return slice(start,start+side)
            box=(slice(None),slice(None),crop(yy),crop(xx))
            r=out[i]
            r[arm+'lp']=lp(2*y[box]-1,2*t[box]-1).item()
            rgb=(y[0].permute(1,2,0)*255).round().byte().cpu().numpy()
            truth=test[i]['truth']
            r[arm+'mae']=np.abs(rgb.astype(float)-truth)[m&(d<=16)].mean()/255
            p=points(rgb,m,False)
            q=points(truth,m,True)
            for name,lo,hi in [('near',0,16),('mid',16,32),('core',32,1000)]:
                def subset(a):
                    dist=d[tuple(a[:,:2].astype(int).T)]
                    return a[(dist>lo)&(dist<=hi)]
                u,v=subset(p),subset(q)
                r[arm+name]=score(u,v,u[:,4])[0]
                if name=='core':
                    k=budgets.setdefault(i,int((u[:,4]>=10).sum()))
                    hit=match(u[np.argsort(-u[:,4],kind='stable')[:k]],v)>=0
                    r[arm+'fp']=k-hit.sum()
                    r[arm+'short']=max(0,k-len(u))
    print('evaluated',arm)
rows=list(out.values())
keys=[]
for metric in ['core','mid','near','lp','mae','fp','short']:
    for tag in ['orig','uniform','depth']:
        keys.append(tag+metric)
    for tag in ['orig','uniform']:
        key='vs'+tag+metric
        keys.append(key)
        for r in rows:r[key]=r['depth'+metric]-r[tag+metric]
write(root/'scores.csv',rows)
summary(rows,keys,'paired')
print('peak MiB',torch.cuda.max_memory_allocated()/2**20)
