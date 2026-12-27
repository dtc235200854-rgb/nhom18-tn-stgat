from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models.tn_stgat import TN_STGAT
from graph_builder import build_edges
from preprocess import standardize

def main():
    torch.manual_seed(42); rng=np.random.default_rng(42); torch.set_num_threads(2)
    n=27; t=28
    coords=np.array([(21.38+(i//6)*.018,105.74+(i%6)*.018) for i in range(n)])
    base=rng.uniform(8,35,n)
    x=rng.normal(size=(t,n,4)).astype('float32')
    x[:,:,0]+=np.arange(t)[:,None]/10
    y=(base[None,:]+.25*np.arange(t)[:,None]+.8*x[:,:,1]+rng.normal(0,.4,(t,n))).astype('float32')
    # predict next quarter using only previous four quarters
    a,b=standardize(x[:18],x[18:]); x=np.concatenate([a,b]); x=torch.tensor(x); y=torch.tensor(y)
    edges=build_edges(coords); model=TN_STGAT(4); opt=torch.optim.Adam(model.parameters(),lr=.003)
    def pred(i): return model(x[i-4:i],edges)
    for epoch in range(15):
        model.train()
        for i in range(4,18):
            p=pred(i); target=y[i]; loss=F.huber_loss(p[:,1],target)
            for j,q in [(0,.05),(2,.95)]:
                e=target-p[:,j]; loss+=torch.maximum(q*e,(q-1)*e).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p=torch.stack([pred(i) for i in range(22,28)]); actual=y[22:28]; err=p[:,:,1]-actual
        print('DEMO synthetic test MAE:',err.abs().mean().item(),'RMSE:',err.square().mean().sqrt().item())
    out=Path(__file__).resolve().parents[1]/'outputs'; out.mkdir(exist_ok=True)
    torch.save(model.state_dict(),out/'demo.pt')
    np.savez(out/'predictions.npz',pred=p.numpy(),actual=actual.numpy())
if __name__=='__main__': main()
