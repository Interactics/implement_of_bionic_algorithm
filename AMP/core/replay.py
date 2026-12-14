"""FIFO replay buffer of policy transitions (s, s') for the discriminator (AMP ADR 0001: 10^6 pairs)."""
import torch


class ReplayBuffer:
    def __init__(self, dim, size=1_000_000, device="cpu"):
        self.data = torch.zeros(size, dim, device=device)
        self.size, self.ptr, self.n = size, 0, 0

    def insert(self, x):
        x = x.detach().to(self.data.device)
        if len(x) >= self.size:                         # only the newest `size` rows fit
            x = x[-self.size:]
        i = (self.ptr + torch.arange(len(x), device=self.data.device)) % self.size
        self.data[i] = x
        self.ptr = (self.ptr + len(x)) % self.size
        self.n = min(self.n + len(x), self.size)

    def sample(self, n):
        if self.n == 0:
            raise RuntimeError("replay buffer is empty")
        return self.data[torch.randint(0, self.n, (n,), device=self.data.device)]

    def __len__(self):
        return self.n
