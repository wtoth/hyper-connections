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
        # x: (batch, seq, dim)
        h = x.unsqueeze(-2).expand(*x.shape[:-1], self.n_residual_streams, x.shape[-1])
        # h: (batch, seq, n_streams, dim)
        output = self._hyperconnections(h)
        return output

    def _hyperconnections(self, H):
        # h - [batch, seq (num_patches), n_residual_streams, dim (token shape)]
        A_m = self.alphas[:,0] # [n_residual_dims]
        A_r = self.alphas[:,1:] # [n_residual_dims x 2]

        layer_input = torch.einsum('bsnd, n->bsnd', H, A_m) # multiple H*A_m along the n_residual_streams axis
        if self.layer_normalization:
            layer_input = torch.layer_norm(layer_input)

        layer_output = self.layer(layer_input) * self.betas
        H_prime = (A_r.unsqueeze(0) * H.unsqueeze(0)).sum(dim=1)
        
        return layer_output + H_prime.T


# this exists to break the input into multiple steams 
# I think a 1x1 conv would work well here
class CreateNStreams(nn.Module):
    def __init__(self, channels, n_residual_streams):
        super().__init__()
        self.n_residual_streams = n_residual_streams
        self.streams = nn.ModuleList([
            nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1) 
            for _ in range(n_residual_streams)
        ])

    def forward(self, x) -> torch.Tensor:
        out = x 
        
        for stream in self.streams:
            # Add the output of each stream to the total
            out = out + stream(x)

class FFN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):

        pass