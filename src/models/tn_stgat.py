import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

class MultiScaleDilatedTCN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(d,d,3,padding=k,dilation=k) for k in (1,2,4))
        self.mix = nn.Conv1d(3*d,d,1)
    def forward(self,x):
        return self.mix(torch.cat([F.relu(m(x)) for m in self.layers],1))

class TN_STGAT(nn.Module):
    def __init__(self, features, d=32):
        super().__init__()
        self.proj=nn.Linear(features,d)
        self.gat=GATv2Conv(d,d,heads=2,concat=False)
        self.tcn=MultiScaleDilatedTCN(d)
        self.gru=nn.GRU(d,d,batch_first=True,bidirectional=True)
        self.att=nn.Linear(2*d,1)
        self.gate=nn.Linear(2*d,d)
        self.head=nn.Linear(d,3)
    def forward(self,x,edges): # [time,nodes,features]
        z=torch.stack([F.relu(self.gat(self.proj(t),edges)) for t in x])
        z=self.tcn(z.permute(1,2,0)).transpose(1,2)
        z,_=self.gru(z)
        h=(z*torch.softmax(self.att(z),dim=1)).sum(1)
        g=torch.sigmoid(self.gate(torch.cat([h,z[:,-1,:h.shape[-1]]],dim=-1)))
        out=self.head(g*h+(1-g)*z[:,-1,:h.shape[-1]])
        mid=F.softplus(out[:,0]); return torch.stack([mid*torch.sigmoid(out[:,1]),mid,mid+F.softplus(out[:,2])],1)
