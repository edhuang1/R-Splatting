import torch
import torch.nn as nn


# ---------------------------
# Hash Embedding
# H tables, B buckets, D dim output (reduced over H)
# ---------------------------

class HashEmbedding(nn.Module):
    def __init__(self, H=4, B=4096, D=64, reduce='sum', seed=20231111):
        """
        H: number of hash tables
        B: buckets per table
        D: embedding dim
        reduce: 'sum' or 'mean'
        """
        super().__init__()
        assert reduce in ['sum','mean']
        self.H, self.B, self.D, self.reduce = H, B, D, reduce
        self.tables = nn.ParameterList([nn.Parameter(torch.randn(B, D) * 0.02) for _ in range(H)])

        # constants for hash computation
        P = 2**61 - 1
        self.register_buffer('P', torch.tensor(P, dtype=torch.long))
        rng = torch.Generator()
        rng.manual_seed(seed)
        self.register_buffer('a', torch.randint(1, P-1, (H,), generator=rng))
        self.register_buffer('b', torch.randint(0, P-1, (H,), generator=rng))

    def forward_id(self, id_tensor):
        """
        id_tensor: scalar long tensor (batch_size=1)
        returns: (1, D)
        """
        a, b, P, B = self.a, self.b, self.P, self.B
        ids = id_tensor.view(1, -1)  # (1,1)
        idx = (a.view(-1,1) * ids + b.view(-1,1)) % P
        idx = (idx % B).long()  # (H,1)

        embs = [self.tables[h][idx[h,0]] for h in range(self.H)]  # list of (D,)
        E = torch.stack(embs, dim=0)  # (H,D)
        out = E.sum(dim=0) if self.reduce == 'sum' else E.mean(dim=0)
        return out.unsqueeze(0)  # (1,D)