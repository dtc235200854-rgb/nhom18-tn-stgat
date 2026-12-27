import torch

def build_edges(coords, radius=0.035):
    # Demo Euclidean distance in degrees, not a road network.
    dist=torch.cdist(torch.tensor(coords,dtype=torch.float32),torch.tensor(coords,dtype=torch.float32))
    return ((dist<=radius)&(dist>0)).nonzero().T.contiguous()
