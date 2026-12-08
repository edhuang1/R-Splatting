import torch
import torch.nn as nn
from net_modules.embedder import *
import numpy as np

class lin_module(nn.Module):
    def __init__(self,
                d_in,
                d_out,
                dims,
                multires=0,
                act_fun=None,last_act_fun=None,weight_norm=False,weight_zero=False,weight_xavier=True):
        super().__init__()
        
        dims = [d_in] + dims + [d_out]
        self.num_layers = len(dims)
        if act_fun==None:
            self.act_fun = nn.Softplus(beta=100)
        else:
            self.act_fun=act_fun
        self.last_act_fun=last_act_fun
        
        for l in range(0, self.num_layers -1):
            out_dim = dims[l + 1]
            lin = nn.Linear(dims[l], out_dim)

            if multires > 0 and l == 0:
                torch.nn.init.constant_(lin.bias, 0.0)
                torch.nn.init.constant_(lin.weight[:, 3:], 0.0)
                torch.nn.init.normal_(lin.weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(out_dim))
            else:
                torch.nn.init.constant_(lin.bias, 0.0)
                torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
            if weight_zero:
                torch.nn.init.normal_(lin.weight, 0.0,0.0)
            if weight_norm:
                lin = nn.utils.weight_norm(lin)
            if weight_xavier:
                torch.nn.init.xavier_normal_(lin.weight)
                torch.nn.init.constant_(lin.bias, 0.0)

            setattr(self, "lin" + str(l), lin)

    def forward(self, inx):

        x = inx
        for l in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(l))
            x = lin(x)
            
            if l==self.num_layers-2:
                if self.last_act_fun is not None:
                    x=self.last_act_fun(x)
            else:
                x = self.act_fun(x)
        return x



        
class SeededMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=[128, 128], act=nn.ReLU(), output_act=None):
        super().__init__()
        layers = []

        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(act)

        layers.append(nn.Linear(dims[-1], output_dim))
        if output_act:
            layers.append(output_act)

        self.mlp = nn.Sequential(*layers)

    def forward(self, z):
        return self.mlp(z)

def generate_seeded_input(input_dim, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(input_dim, generator=g)
        
