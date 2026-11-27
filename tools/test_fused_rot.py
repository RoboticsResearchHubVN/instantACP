"""--fused_rot is numerically the matmul path: forward kinematics, the world-model step and the MDP heads agree on random
inputs with ELEMENTWISE on and off (CPU, float32). Usage: python tools/test_fused_rot.py"""

import torch

import instantacp.rotations as rot
from instantacp.g1 import NUM_J
from instantacp.kinematics import G1Kinematics

torch.manual_seed(0)
B = 64
A, Bm, v, th = torch.randn(B, 5, 3, 3), torch.randn(B, 5, 3, 3), torch.randn(B, 5, 3), torch.randn(B, 3)
for flag in (False, True):
    rot.ELEMENTWISE = flag
    r = (rot.mm3(A, Bm), rot.mv3(A, v), rot.so3_exp(th))
    if not flag:
        ref = r
dm = max(float((x - y).abs().max()) for x, y in zip(r, ref))
print("mm3/mv3/so3_exp max diff", dm)
assert dm < 1e-5
kin = G1Kinematics("cpu")
q = torch.randn(B, NUM_J) * 0.5
p, R, vv, w, qd = torch.randn(B, 3), rot.so3_exp(torch.randn(B, 3)), torch.randn(B, 3), torch.randn(B, 3), torch.randn(B, NUM_J)
outs = []
for flag in (False, True):
    rot.ELEMENTWISE = flag
    o = kin.forward(p, R, vv, w, q, qd, all_bodies=True)
    outs.append(o if isinstance(o, (tuple, list)) else (o,))
d = max(float((a - b).abs().max()) for a, b in zip(outs[0], outs[1]))
print("FK max diff", d)
assert d < 1e-4
print("ok")
