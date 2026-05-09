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
    def __init__(self, n_residual_streams, layer_type, layer_normalization=True):
        super().__init__()
        self.n_residual_streams = n_residual_streams
        self.layer_normalization = layer_normalization
        self.alphas = nn.Parameter(torch.rand(n_residual_streams, 3)) # generate nx3 alpha learnable scalars
        self.betas = nn.Parameter(torch.rand(n_residual_streams)) # generate n beta learnable scalars
        self.create_n_streams = CreateNStreams(n_residual_streams)
        if layer_type == "vit":
            self.layer = ViT()
        else:
            self.layer = FFN()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the paper describes these as 
        h = self.create_n_streams(x)
        output = self._hyperconnections(h)
        return output

    def _hyperconnections(self, H):
        A_m = self.alphas[:,0] # break out first column
        A_r = self.alphas[:,1:] # get rest of the columns

        layer_input = (H * A_m).sum(dim=0) 
        if self.layer_normalization:
            layer_input = torch.layer_norm(layer_input)

        layer_output = self.layer(layer_input) * self.betas
        H_prime = (A_r.unsqueeze(0) * H.unsqueeze(0)).sum(dim=1)
        
        return layer_output + H_prime.T


# this exists to break the input into multiple steams 
# I think a 1x1 conv would work well here
class CreateNStreams(nn.Module):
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