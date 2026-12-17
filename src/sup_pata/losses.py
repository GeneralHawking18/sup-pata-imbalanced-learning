"""VICReg loss without the expander (notebook cell 25; Bardes et al., 2022)."""
import torch
import torch.nn.functional as F
from torch import nn


class VICregLoss(nn.Module):
    def __init__(self, alpha=25, beta=25, gamma=1, epsilon=1e-4):
        super(VICregLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, z, z_dash):
        # Invariance term
        sim_loss = F.mse_loss(z, z_dash)

        # Variance term
        std_z = torch.sqrt(z.var(dim=0) + self.epsilon)
        std_z_dash = torch.sqrt(z_dash.var(dim=0) + self.epsilon)
        std_loss = torch.mean(F.relu(self.gamma - std_z)) + torch.mean(F.relu(self.gamma - std_z_dash))

        # Covariance term
        z = z - z.mean(dim=0)
        z_dash = z_dash - z_dash.mean(dim=0)
        N, D = z.size()
        cov_z = (z.T @ z) / (N - 1)
        cov_z_dash = (z_dash.T @ z_dash) / (N - 1)
        cov_loss = self.off_diagonal(cov_z).pow(2).sum() / D + self.off_diagonal(cov_z_dash).pow(2).sum() / D

        # Total loss
        loss = self.alpha * sim_loss + self.beta * std_loss + self.gamma * cov_loss
        return loss
