"""(dev, algorithm) Adversarial motion prior (AMP, Peng et al. 2021) for goal reaching.

The goal-reaching reward (move2goal / standatgoal) says nothing about how the robot moves, so any gait that reaches the
goal scores the same and the planner's hindsight labels copy it. A discriminator D learns to tell transitions (s, s')
of the reference clips from transitions of the goal-reaching environments; its least-squares style reward
max(0, 1 - (D - 1)^2 / 4) is added to the goal reward. It is differentiable in the state, so the imagined return
backpropagates through it like the other reward terms.

Transition features: per state the root's linear and angular velocity in the base frame, gravity in the base frame,
joint positions (minus the default pose) and joint velocities, for s and s'. Heading-, position- and terrain-free.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .motion import CONTROL_DT


def state_features(S, default_q: torch.Tensor) -> torch.Tensor:
    _, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    vb = (Rt @ v.unsqueeze(-1)).squeeze(-1)
    wb = (Rt @ w.unsqueeze(-1)).squeeze(-1)
    g = R[..., 2, :]  # R^T e_z: gravity direction in the base frame
    return torch.cat((vb, wb, g, q - default_q, qd), -1)


def transition_features_fd(S0, S1, default_q: torch.Tensor) -> torch.Tensor:
    """(--style_feat fd) no measured velocities: gravity and q - q0 of s and s', and the root's linear and angular
    velocity over the step by finite differences in s's base frame (the joints' by q' - q, implicit). Clip and simulator
    transitions are then computed the same way, so D cannot tell them apart by velocity noise."""
    p0, R0, _, _, q0, _ = S0
    p1, R1, _, _, q1, _ = S1
    R0t = R0.transpose(-1, -2)
    vb = (R0t @ ((p1 - p0) / CONTROL_DT).unsqueeze(-1)).squeeze(-1)
    D = R1 @ R0t  # one step's rotation (small): its rotation vector by the smooth small-angle vee((D - D^T) / 2)
    w = torch.stack((D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]), -1) / (2 * CONTROL_DT)
    wb = (R0t @ w.unsqueeze(-1)).squeeze(-1)
    return torch.cat((R0[..., 2, :], q0 - default_q, R1[..., 2, :], q1 - default_q, vb, wb), -1)


class StyleDisc(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (1024, 512)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std).squeeze(-1)


class MotionPrior:
    """The clip transitions (real) and the discriminator with its update and reward."""

    def __init__(self, motion, default_q: torch.Tensor, device: str, lr: float = 1e-4, gp: float = 5.0, feat: str = "state"):
        self.motion, self.default_q, self.gp, self.feat = motion, default_q, gp, feat
        f = torch.arange(motion.num_frames, device=device)
        self.real_idx = f[f != motion.clip_end[motion.clip_id]]  # frames with a successor in their clip
        x = self.real(min(len(self.real_idx), 200_000))
        self.disc = StyleDisc(x.shape[-1]).to(device)
        self.disc.mean.copy_(x.mean(0)), self.disc.std.copy_(x.std(0).clamp(min=1e-2))
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=lr, betas=(0.9, 0.999))

    def _clip_state(self, i: torch.Tensor):
        m = self.motion
        return m.root_p[i], m.root_R[i], m.root_v[i], m.root_w[i], m.q[i], m.qd[i]

    def features(self, S0, S1) -> torch.Tensor:
        if self.feat == "fd":
            return transition_features_fd(S0, S1, self.default_q)
        return torch.cat((state_features(S0, self.default_q), state_features(S1, self.default_q)), -1)

    @torch.no_grad()
    def real(self, B: int) -> torch.Tensor:
        i = self.real_idx[torch.randint(0, len(self.real_idx), (B,), device=self.real_idx.device)]
        return self.features(self._clip_state(i), self._clip_state(i + 1))

    def reward(self, S0, S1) -> torch.Tensor:
        """(B,) style reward in [0, 1], differentiable in the states."""
        d = self.disc(self.features(S0, S1))
        return (1 - 0.25 * (d - 1) ** 2).clamp(min=0)

    def update(self, fake: torch.Tensor) -> dict:
        """One least-squares GAN step (real -> 1, fake -> -1) with a gradient penalty on the real samples."""
        real = self.real(fake.shape[0]).requires_grad_(True)
        d_real, d_fake = self.disc(real), self.disc(fake)
        grad = torch.autograd.grad(d_real.sum(), real, create_graph=True)[0]
        gp = (grad**2).sum(-1).mean()
        loss = ((d_real - 1) ** 2).mean() + ((d_fake + 1) ** 2).mean() + self.gp * gp
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            style = (1 - 0.25 * (d_fake - 1) ** 2).clamp(min=0).mean()
        return {"d_loss": loss.detach(), "d_real": d_real.detach().mean(), "d_fake": d_fake.detach().mean(), "style_sim": style, "d_gp": gp.detach()}
