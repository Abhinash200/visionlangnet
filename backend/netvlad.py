import torch
import torch.nn as nn
import torch.nn.functional as F

class NetVLAD(nn.Module):
    def __init__(self, clusters=16, dim=2048):
        super().__init__()
        self.K = clusters
        self.D = dim
        self.centroids = nn.Parameter(torch.rand(self.K, self.D))

    def forward(self, x):
        N, C, H, W = x.shape
        x_flat = x.view(N, C, -1)
        soft_assign = torch.softmax(x_flat.permute(0, 2, 1) @ self.centroids.T, dim=-1)
        vlad = torch.zeros([N, self.K, self.D], device=x.device)
        for k in range(self.K):
            residual = x_flat.permute(0, 2, 1) - self.centroids[k]
            vlad[:, k, :] = (soft_assign[:, :, k].unsqueeze(2) * residual).sum(dim=1)
        vlad = F.normalize(vlad, p=2, dim=2)
        vlad = vlad.view(N, -1)
        return vlad
