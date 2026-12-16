"""Explain a fitted environmental model using grouped Shapley values, expected gradients and ALE."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from refit import inputs, sha, build, TYPES as strains
from SIRS_PINN_v2.models.networks import IndependentStrainCalendarRawLogitBetaNet as Net

var = ['Temp','AH','SO2','NO2','RSP','O3','UV_Index']

def pred(m,s,w,idx):
    raw,_=m.branches[s](w.double())
    return torch.nn.functional.softplus(raw.flatten()+m.calendar_raw_logits()[idx,strains.index(s)])+torch.finfo(torch.float64).eps
def beta(m,s,v,idx):
    return pred(m,s,torch.tensor(v),idx).detach().numpy()
def backgrounds(N):return np.random.default_rng(0).choice(N,32,replace=False)
def coalition_matrix(k):
    M=np.zeros((2**k,k))
    for z in range(2**k):
        for g in range(k):
            if z & (1<<g):continue
            a=1/(k*math.comb(k-1,z.bit_count()))
            M[z,g]-=a;M[z+(1<<g),g]+=a
    assert np.allclose(M.sum(1),np.r_[-1,np.zeros(2**k-2),1])
    return M
@torch.no_grad()
def exact(m,x,t):
    N,L,_=x.shape
    truth=beta(m,t,x,np.arange(N))
    M=coalition_matrix(7)
    bg=backgrounds(N);b=x[bg]
    idx=np.repeat(np.arange(N),32)
    masks=(np.arange(128)[:,None]&(1<<np.arange(7)))!=0
    scores=np.empty((N,128,2))
    for k,mask in enumerate(masks):
        if k==127:
            scores[:,k]=truth[:,None];continue
        z=np.where(mask[None,None,None,:],x[:,None,:,:],b[None,:,:,:]).reshape(-1,L,7)
        vals=np.concatenate([beta(m,t,z[i:i+1024],idx[i:i+1024]) for i in range(0,len(idx),1024)])
        scores[:,k]=vals.reshape(N,2,16).mean(2)
    parts=scores.transpose(2,0,1)@M
    phi=parts.mean(0)
    err=float(abs(phi.sum(1)-truth+scores[:,0].mean(1)).max())
    assert err<1.e-11 and np.isfinite(parts).all()
    return phi,parts,err
def draw(x,seed=0):
    N=len(x);v=torch.tensor(x,dtype=torch.float32)
    bg=v[backgrounds(N)]
    ids=[];u=[]
    for i in range(N):
        rng=np.random.RandomState(seed+i)
        for _ in range(64):
            ids.append(rng.choice(32));u.append(rng.uniform())
    base=bg[ids]
    inp=v.repeat_interleave(64,dim=0)
    a=torch.tensor(np.asarray(u),dtype=torch.float32)[:,None,None]
    b=torch.tensor(1-np.asarray(u),dtype=torch.float32)[:,None,None]
    return a*inp+b*base,(inp-base).numpy(),np.repeat(np.arange(N),64)
def phi_eg(m,t,x,sm):
    v,delta,ix=sm
    gr=[]
    for k in range(0,len(v),512):
        u=v[k:k+512].clone().requires_grad_()
        out=pred(m,t,u,ix[k:k+512]).float()
        gr.append(torch.autograd.grad(out.sum(),u)[0].numpy())
    return (np.concatenate(gr)*delta).reshape(len(x),64,x.shape[1],7).mean(1).astype(float)
def ale(m,t,x,k):
    n=len(x);z=x.reshape(n,-1)[:,k]
    edges=np.quantile(z,np.linspace(0,1,11))
    ids=np.searchsorted(edges[1:-1],z,side='right')
    cnt=np.bincount(ids,minlength=10)
    assert cnt.min()>0
    def at(i):
        v=x.copy()
        v[:,k//7,k%7]=edges[ids+i]
        return beta(m,t,v,np.arange(n))
    diff=np.bincount(ids,weights=at(1)-at(0))/cnt
    r=diff.cumsum()-.5*diff
    return np.r_[edges,cnt,r-np.average(r,weights=cnt)]

def load_fit(path, dat):
    # A checkpoint produced by the original training code can also be analysed.
    if path.is_file():
        ck = torch.load(path, weights_only=True, map_location='cpu')
        x, _, cal, dates = inputs(dat, 'grid', 4)
        model = Net(**ck['model_kwargs']).double()
        model.load_state_dict(ck['model_state_dict'])
        np.testing.assert_allclose(model.calendar_basis.detach().numpy(), cal, atol=1e-14, rtol=0)
    else:
        meta = json.loads((path / 'run.json').read_text())
        if meta['arm'] != 'E':
            raise ValueError('Choose an environmental fit.')
        x, y, cal, dates = inputs(dat, meta['design'], meta['length'])
        if [sha(a) for a in (x,y,cal)] != [meta[k] for k in ('x','y','calendar')]:
            raise ValueError('Inputs differ from those used in the fit.')
        _, model = build(meta['cell'],meta['seed'],'E',x,cal)
        model.double()
        model.load_state_dict(torch.load(path/'model.pt', weights_only=True, map_location='cpu'))
        model.eval()
        with np.load(path/'fit.npz') as fit:
            for j,t in enumerate(strains):
                np.testing.assert_allclose(beta(model,t,x,np.arange(len(x))),fit['beta'][:,j],
                                           rtol=0,atol=1e-10)
    return model.eval().requires_grad_(False), x, dates


def observed_surface(m,t,x,dates,reference,full):
    cols = [(-1,6),(-1,1)] if t=='H3' else [(-2,0),(-2,5)]
    js = [lag*7+j for lag,j in cols]
    values = x.reshape(len(x),-1)[:,js]
    lo,hi = np.quantile(values,[.05,.95],axis=0)
    obs = values[((values>=lo-1e-12)&(values<=hi+1e-12)).all(1)]
    peak = int(np.argmax(beta(reference,t,x,np.arange(len(x)))))
    def predict(model, i):
        v = np.repeat(x[i:i+1],len(obs),axis=0)
        v.reshape(len(obs),-1)[:,js] = obs
        return beta(model,t,v,i)
    rows = []
    for i in (range(len(x)) if full else [peak]):
        u,v = predict(reference,i),predict(m,i)
        rows.append(dict(strain=t,week=dates[i],fixed=i==peak,n=len(obs),
                         r=np.corrcoef(u,v)[0,1],span=np.ptp(v)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('fit',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--all-backgrounds',action='store_true')
    args = parser.parse_args()
    m,x,dates = load_fit(args.fit,args.inputs)
    if args.reference:
        reference, xx, dd = load_fit(args.reference,args.inputs)
        if not np.array_equal(xx,x) or not np.array_equal(dd,dates):
            raise ValueError('Use a reference with identical weeks and histories.')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    draw_set = draw(x)
    singles, groups, pairs = [], [], []
    for t in strains:
        print('Computing',t,flush=True)
        ph = phi_eg(m,t,x,draw_set)
        mag = np.abs(ph).mean(0).reshape(-1)
        mag /= mag.sum()
        ranks = rankdata(-mag)
        for k,share in enumerate(mag):
            vals = ale(m,t,x,k)[-10:]
            label = var[k%7]+'_L'+str(x.shape[1]-k//7)
            singles.append(dict(strain=t,feature=label,rank=ranks[k],share=share,
                                delta=vals[-1]-vals[0], **{'bin'+str(i+1):v for i,v in enumerate(vals)}))
        phi,parts,err = exact(m,x,t)
        shares = np.abs(phi).mean(0)
        shares /= shares.sum()
        ranks = rankdata(-shares)
        halves = rankdata(-np.abs(parts).mean(1),axis=1)
        for k,name in enumerate(var):
            groups.append(dict(strain=t,variable=name,share=shares[k],rank=ranks[k],
                               half1=halves[0,k],half2=halves[1,k],residual=err))
        if args.reference and t in ('H3','B'):
            pairs.extend(observed_surface(m,t,x,dates,reference,args.all_backgrounds))
    pd.DataFrame(singles).to_csv(out/'individual.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'grouped.csv',index=False)
    if pairs:
        pd.DataFrame(pairs).to_csv(out/'surface.csv',index=False)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
