import torch
from torch import nn
from transformer import ViT

# NOTES
# I want connections to be per stream and have the model iterate through each stream

class HyperConnections(nn.Module):
    def __init__(self, n_residual_streams):
        super().__init__()
        self.n_residual_streams = n_residual_streams

    def forward(self, x):

        pass

class HyperConnectionBlock(nn.Module): 
    def __init__(self, n_residual_streams, layer_type):
        super().__init__()
        self.n_residual_streams = n_residual_streams
        self.alphas = nn.Parameter(torch.rand(n_residual_streams, 3)) # generate nx3 alpha learnable scalars
        self.betas = nn.Parameter(torch.rand(n_residual_streams)) # generate n beta learnable scalars
        if layer_type == "vit":
            self.layer = ViT()
        else:
            self.layer = FFN()

        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the paper describes these as 
        pass


# this exists to break the input into multiple steams 
# I think a 1x1 conv would work well here
class CreateStreams(nn.Module):
    def __init__(self, n_residual_streams):
        super().__init__()
        self.n_residual_streams = n_residual_streams

    def forward(self, x) -> torch.Tensor:

        pass

class FFN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):

        pass