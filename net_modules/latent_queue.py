"""Per-appearance dynamic FIFO latent queues for view-invariant contrastive learning."""

import torch


class MultiAppearanceQueue:
    """Maintains M+1 fixed-length FIFO subqueues of L2-normalized latent codes.

    Each entry stores (latent, view_uid) so positive lookup can exclude
    same-view self-matches when other views of the same appearance exist.
    """

    def __init__(
        self,
        num_appearances: int,
        latent_dim: int,
        queue_size: int = 50,
        device="cuda",
    ):
        self.num_appearances = max(1, int(num_appearances))
        self.latent_dim = int(latent_dim)
        self.queue_size = int(queue_size)
        self.device = torch.device(device)

        self.queues = torch.zeros(
            (self.num_appearances, self.queue_size, self.latent_dim),
            device=self.device,
        )
        self.view_uids = torch.full(
            (self.num_appearances, self.queue_size),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self.ptrs = [0] * self.num_appearances
        self.counts = [0] * self.num_appearances

    @torch.no_grad()
    def enqueue(self, appearance_id: int, latent: torch.Tensor, view_uid: int = -1):
        z = latent.detach().reshape(-1).to(self.device)
        idx = self.ptrs[appearance_id]
        self.queues[appearance_id, idx] = z
        self.view_uids[appearance_id, idx] = int(view_uid)
        self.ptrs[appearance_id] = (idx + 1) % self.queue_size
        self.counts[appearance_id] = min(self.counts[appearance_id] + 1, self.queue_size)

    @torch.no_grad()
    def get_positives(self, appearance_id: int, exclude_view_uid: int = None) -> torch.Tensor:
        count = self.counts[appearance_id]
        if count == 0:
            return torch.empty((0, self.latent_dim), device=self.device)
        latents = self.queues[appearance_id, :count]
        if exclude_view_uid is not None:
            mask = self.view_uids[appearance_id, :count] != int(exclude_view_uid)
            if mask.any():
                return latents[mask]
        return latents

    @torch.no_grad()
    def get_negatives(self, appearance_id: int) -> torch.Tensor:
        parts = [
            self.queues[m, : self.counts[m]]
            for m in range(self.num_appearances)
            if m != appearance_id and self.counts[m] > 0
        ]
        if not parts:
            return torch.empty((0, self.latent_dim), device=self.device)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def get_all(self) -> torch.Tensor:
        parts = [
            self.queues[m, : self.counts[m]]
            for m in range(self.num_appearances)
            if self.counts[m] > 0
        ]
        if not parts:
            return torch.empty((0, self.latent_dim), device=self.device)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def sample_one_per_appearance(self) -> torch.Tensor:
        """Sample one recent detached latent from each populated appearance subqueue."""
        samples = []
        for m in range(self.num_appearances):
            cnt = self.counts[m]
            if cnt > 0:
                idx = int(torch.randint(0, cnt, (1,)).item())
                samples.append(self.queues[m, idx])
        if not samples:
            return torch.empty((0, self.latent_dim), device=self.device)
        return torch.stack(samples, dim=0)
