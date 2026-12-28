"""Frozen AnyFlow 2.0 H3-Ref2VA-33B for the resident BF16 CodecOPSD trainer.

The curvature head uses the interval integral from NVlabs/AnyFlow 2.0 (Apache-2.0).
The student adds a separate trainable CodecOPSD adapter. Both paths keep the
AnyFlow block projections, token refiner and curvature heads enabled.
"""

import torch
import torch.nn.functional as F
from torch import nn

from codecopsd.pipelines.minimax_h3_ref2va.samplers import AllRowsLoRALinear

from ..dataloader import file_sha256

NUM_BASIS = 128
SHIFTS = {"proj_out": 12.0, "audio_proj_out": 3.0}
PREFIX = "base_model.model."


def _horizon_weights(value, num_basis):
    value = value.float().clamp(0.0, 1.0)
    centers = torch.linspace(0.0, 1.0, num_basis, device=value.device, dtype=value.dtype)
    return (1.0 - (value.unsqueeze(-1) - centers).abs() * (num_basis - 1)).clamp_min(0.0)


def _raw_time(model_time, shift):
    model_time = model_time.double()
    return (1 - model_time) / (1 + (shift - 1) * model_time)


def coefficients(t, r, shift, num_basis=NUM_BASIS):
    """Compute the curvature basis weights for each interval in H3 model time, where 1 means clean."""
    qa, qb = torch.broadcast_tensors(_raw_time(t, shift), _raw_time(r, shift))
    start, end = 1 - qa, 1 - qb
    eps = 1e-5
    in_range = (start >= -eps) & (start <= 1 + eps) & (end >= -eps) & (end <= 1 + eps) & (start <= end + eps)
    if not torch.all(in_range):
        raise ValueError("AnyFlow 2.0 head: query intervals must follow descending raw time within [0, 1]")
    start, end = start.clamp(0, 1), end.clamp(0, 1)
    point = _horizon_weights(start, num_basis)
    spacing = 1.0 / (num_basis - 1)
    centers = torch.linspace(0, 1, num_basis, device=start.device, dtype=start.dtype)
    k = shift - 1

    def integrate_segment(left, right, slope, value_at_left):
        length = (right - left).clamp_min(0)
        z_left = 1 + k * (1 - left)
        z_right = z_left - k * length
        mass = shift * length / (z_left * z_right)
        beta = k * length / z_left
        small = beta.abs() < 1e-3
        safe_beta = torch.where(small, torch.full_like(beta, 0.5), beta)
        fraction = (safe_beta + (1 - safe_beta) * torch.log1p(-safe_beta)) / safe_beta.square()
        fraction = torch.where(small, 0.5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
        return mass * (value_at_left + slope * length * fraction)

    left = torch.maximum(start[..., None], centers - spacing)
    right = torch.minimum(end[..., None], centers)
    rising = integrate_segment(left, right, 1 / spacing, 1 + (left - centers) / spacing)
    left = torch.maximum(start[..., None], centers)
    right = torch.minimum(end[..., None], centers + spacing)
    falling = integrate_segment(left, right, -1 / spacing, 1 - (left - centers) / spacing)
    interval = end - start
    z_start = 1 + k * (1 - start)
    z_end = 1 + k * (1 - end)
    delta = shift * interval / (z_start * z_end)
    safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
    avg = (rising + falling) / safe_delta[..., None]
    return torch.where((interval < 1e-6)[..., None], point.double(), avg).float()


class AnyFlow2Head(nn.Module):
    """Mix 128 frozen projection bases per token using the current timestep and interval endpoint."""

    def __init__(self, base, down, up, shift, num_basis=NUM_BASIS):
        super().__init__()
        out_features, in_features = base.weight.shape
        weight = base.weight.detach().float()
        delta = up.float() @ down.float()  # [num_basis * out, in], alpha / rank = 1
        bases = weight.repeat(num_basis, 1) + delta.to(weight.device)
        self.bases = nn.Parameter(bases.view(num_basis, out_features, in_features), requires_grad=False)
        bias = base.bias.detach().float() if base.bias is not None else torch.zeros(out_features)
        self.bias = nn.Parameter(bias.repeat(num_basis).view(num_basis, out_features), requires_grad=False)
        self.shift, self.num_basis, self.out_features = float(shift), num_basis, out_features
        self.ctx = None

    def forward(self, hidden_states):
        if self.ctx is None:
            raise RuntimeError("AnyFlow2Head needs the (t, r) context of the call (velocity)")
        t, r, indices = self.ctx
        r = t if r is None else r
        coeffs = coefficients(t.float(), r.float(), self.shift, self.num_basis).to(self.bases.device)  # [P, K]
        weight = torch.einsum("pk,koi->poi", coeffs, self.bases)  # [P, out, in]
        bias = coeffs @ self.bias  # [P, out]
        x = hidden_states.to(weight.dtype)
        out = x.new_empty(*x.shape[:-1], self.out_features)
        for p in range(len(coeffs)):
            rows = (indices == p).nonzero().squeeze(1)
            if rows.numel():
                out[:, rows] = F.linear(x[:, rows], weight[p], bias[p])
        return out


@torch.no_grad()
def apply_anyflow2(model, path):
    """Load the frozen Ref2VA EMA before adding the trainable CodecOPSD adapter."""
    if file_sha256(path) != ANYFLOW_SHA:
        raise ValueError("Expected AnyFlow 2.0 H3-Ref2VA 33B four-step EMA")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["ema"]
    names = sorted({k[len(PREFIX) :].rsplit(".lora_", 1)[0] for k in state})
    wrapped, heads = 0, []
    for name in names:
        down = state[f"{PREFIX}{name}.lora_A.real.weight"]
        up = state[f"{PREFIX}{name}.lora_B.real.weight"]
        if name.endswith(".basis_proj"):
            attr = name[: -len(".basis_proj")]
            base = getattr(model, attr)
            device = base.weight.device
            setattr(model, attr, AnyFlow2Head(base, down.to(device), up.to(device), SHIFTS[attr]))
            heads.append(attr)
            continue
        parent, child = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        base = module[int(child)] if child.isdigit() else getattr(module, child)
        if (
            not isinstance(base, nn.Linear)
            or down.shape != (256, base.in_features)
            or up.shape != (base.out_features, 256)
        ):
            raise ValueError(f"Unexpected adapter target {name}")
        layer = AllRowsLoRALinear(base, down.to(torch.bfloat16).clone(), up.to(torch.bfloat16).clone(), 1.0)
        if child.isdigit():
            module[int(child)] = layer
        else:
            setattr(module, child, layer)
        wrapped += 1
    if wrapped != 312 or len(state) != 628 or sorted(heads) != sorted(SHIFTS):
        raise RuntimeError(f"AnyFlow 2.0 file {path}: heads {heads}, expected {sorted(SHIFTS)}")

    return dict(file=str(path), lora_layers=wrapped, heads=heads, num_basis=NUM_BASIS)


ANYFLOW_SHA = "e5ece99e7dfafa23cffa0cb87f5361f60b48ba6cde1504331901546d08f22e09"


class FlowGrid:
    """Four intervals in H3 model time. The final raw interval has relative length 0.6."""

    def __init__(self, shift, device):
        raw = torch.linspace(1.0, 0.0, 5, device=device, dtype=torch.float64)
        raw[:-1] = 1 - torch.arange(4, device=device, dtype=torch.float64) / 3.6
        raw = raw.float()
        self.sigmas = shift * raw / (1 + (shift - 1) * raw)
        self.timesteps = 1 - self.sigmas
        self.pos = 0

    def step(self, prediction, timestep, sample, return_dict=False):
        if self.pos >= 4 or return_dict or not torch.equal(timestep, self.timesteps[self.pos]):
            raise RuntimeError("Invalid AnyFlow rollout position")
        self.pos += 1
        return (sample + (self.timesteps[self.pos] - timestep) * prediction,)


def time_pairs(row_t, num_text, num_audio, start, endpoints, ref_time, num_audio_reference=0):
    # At step zero both modalities have t=0 but different endpoints.
    row_r = torch.empty_like(row_t)
    row_r.fill_(endpoints[0])
    target_start = num_text + num_audio_reference
    row_r[num_text:target_start] = 1.0
    row_r[target_start : target_start + num_audio] = endpoints[1]
    row_r[start:] = ref_time
    pairs, index = torch.unique(torch.stack((row_t, row_r), dim=1), dim=0, sorted=True, return_inverse=True)
    return pairs[:, 0].contiguous(), pairs[:, 1].contiguous(), index
