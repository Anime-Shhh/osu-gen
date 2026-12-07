"""[G] Placement: rectified-flow DiT over the object sequence.

State per object (normalized): head (x/256-1, y/192-1) and, for sliders, 32 unit
heading vectors of equal arc-length steps; the pixel length is *given* (from SV x
duration), so ``path = head + cumsum(heading * length / 32)`` is exact in length.
Velocity prediction, self-conditioning, t=1 is data. During the last part of
sampling the predicted clean state is constrained (exact stacks, decluttering of
objects drawn over earlier ones still on screen, combo-group translation into the
playfield) and re-noised consistently, so the remaining steps adapt to the change.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .blocks import Backbone, ConvFrontend, FourierScalar, gather_frames, no_style, style_condition

H = 32
STATE = 2 + 2 * H
SCALE = torch.tensor([256.0, 192.0])

# The legal footprint, shared by projection, validation and the eval checker (src.v3.eval.metrics).
# Heads: every ranked human head lies inside the 512x384 playfield. Slider bodies: humans routinely run
# them past the playfield into osu!'s visible 4:3 area (val300: 220/300 charts, median 8 px, max 57 px
# left / 34 right / 22 top / 7.6 bottom), so bodies are bounded by that area (the playfield is drawn
# 8 px low, hence the smaller bottom margin). How far bodies overshoot is a style distribution, not a fault.
HEAD_LO, HEAD_HI = (0.0, 0.0), (512.0, 384.0)
BODY_LO, BODY_HI = (-64.0, -56.0), (576.0, 424.0)


def out_of_bounds(hp, pts, kind, tol: float = 1.0):
    """Per object: head outside the playfield, or (sliders) body centerline outside the visible area."""
    lo_h, hi_h = hp.new_tensor(HEAD_LO) - tol, hp.new_tensor(HEAD_HI) + tol
    lo_b, hi_b = pts.new_tensor(BODY_LO) - tol, pts.new_tensor(BODY_HI) + tol
    head = ((hp < lo_h) | (hp > hi_h)).any(-1)
    body = ((pts < lo_b) | (pts > hi_b)).any(-1).any(-1) & (kind == 1)
    return (head | body) & (kind != 2)


class PlacementModel(nn.Module):
    def __init__(self, *, d: int = 512, depth: int = 12, heads: int = 8, audio_dim: int = 130, audio_feat: int = 48,
                 frontend_width: int = 128, cond_dim: int = 256, n_scal: int = 6, dropout: float = 0.1,
                 n_mappers: int = 0, n_tags: int = 0):
        super().__init__()
        self.frontend = ConvFrontend(audio_dim, frontend_width, audio_feat, depth=5)
        self.audio_in = nn.Linear(5 * audio_feat, d)
        self.audio_null = nn.Parameter(torch.zeros(d))
        self.embeds = nn.ModuleDict({"kind": nn.Embedding(3, d), "nc": nn.Embedding(2, d), "stack": nn.Embedding(3, d),
                                     "spans": nn.Embedding(33, d), "tick": nn.Embedding(48, d), "bim": nn.Embedding(17, d)})
        self.scal_in = nn.Linear(n_scal, d)
        self.state_in = nn.Linear(2 * STATE, d)
        self.t_embed = FourierScalar(cond_dim, nullable=False)   # flow time is never dropped
        self.cond_scalars = nn.ModuleDict({k: FourierScalar(cond_dim) for k in ("stars", "ar", "od", "cs", "hp", "sm")})
        self.era_embed = nn.Embedding(10, cond_dim)
        self.source_embed = nn.Embedding(3, cond_dim)                         # human, teacher, null
        self.n_mappers = n_mappers                                            # style; 0 = unknown/none
        if n_mappers:
            self.mapper_embed = nn.Embedding(n_mappers + 1, cond_dim)
            nn.init.zeros_(self.mapper_embed.weight)                          # fine-tune starts as the base model
        self.n_tags = n_tags
        if n_tags:
            self.tag_embed = nn.Embedding(n_tags + 1, cond_dim, padding_idx=0)
            nn.init.zeros_(self.tag_embed.weight)
        self.backbone = Backbone(d, depth, heads, cond_dim, dropout, rope_base=1000.0)
        self.out = nn.Linear(d, STATE)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def condition(self, batch, t, keep=None):
        keep = keep or {}
        scaled = {"stars": batch["stars"] / 10, "ar": batch["ar"] / 10, "od": batch["od"] / 10,
                  "cs": batch["cs"] / 10, "hp": batch["hp"] / 10, "sm": batch["sm"] / 4}
        c = sum(self.cond_scalars[k](v, keep.get(k)) for k, v in scaled.items()) + self.t_embed(t)
        era = batch["era"].clamp(0, 8)
        if "era" in keep:
            era = torch.where(keep["era"], era, torch.full_like(era, 9))
        source = batch["source"]
        if "source" in keep:
            source = torch.where(keep["source"], source, torch.full_like(source, 2))
        return c + self.era_embed(era) + self.source_embed(source) + style_condition(self, batch, keep, era)

    def encode(self, batch, audio_keep=None):
        feats = self.frontend(batch["audio"])
        a = self.audio_in(gather_frames(feats, batch["apos"]).flatten(2))
        if audio_keep is not None:
            a = torch.where(audio_keep[:, None, None], a, self.audio_null.to(a.dtype))
        tok = a + self.scal_in(batch["scal"]) + sum(self.embeds[k](batch[k]) for k in self.embeds)
        return tok

    def forward(self, x_t, x_sc, t, tokens, cond, batch):
        h = tokens + self.state_in(torch.cat([x_t, x_sc], -1))
        h = self.backbone(h, cond, batch["beat_pos"], batch["mask"])
        return self.out(h)


# ------------------------------------------------------------------ state ----

def pack(head, path):
    return torch.cat([head, path.flatten(-2)], -1)


def unpack(x):
    return x[..., :2], x[..., 2:].unflatten(-1, (H, 2))


def state_mask(batch):
    """[B, N, STATE] dims that carry signal (heads of non-spinners, paths of sliders)."""
    m = torch.zeros(*batch["mask"].shape, STATE, dtype=torch.bool, device=batch["mask"].device)
    m[..., :2] = (batch["kind"] != 2)[..., None] & batch["mask"][..., None]
    m[..., 2:] = (batch["kind"] == 1)[..., None] & batch["mask"][..., None]
    return m


def to_pixels(head, path, length):
    """Normalized state -> head px [B,N,2], path px [B,N,H+1,2] (exact length)."""
    scale = SCALE.to(head.device, head.dtype)
    hp = (head + 1) * scale
    u = F.normalize(path.float(), dim=-1)
    steps = u * (length[..., None, None] / H)
    pts = hp[..., None, :] + torch.cat([torch.zeros_like(steps[..., :1, :]), steps.cumsum(-2)], -2)
    return hp, pts


def exits(hp, pts, spans):
    odd = (spans % 2 == 1)[..., None]
    return torch.where(odd, pts[..., -1, :], hp)


# ----------------------------------------------------------- constraints ----

def project_playfield(hp, pts, kind, nc, valid):
    """Translate combo groups (or single objects if a group cannot fit) into the legal footprint
    (heads in 512x384, slider bodies in the visible area; see HEAD_LO / BODY_LO). A slider too long for any
    translation (val300: a 2,400 px slider on an 8-star chart) has its body folded at the walls (:func:`fold_body`).

    Returns translated head/path pixels and the per-object displacement (px).
    """
    hp, pts = hp.clone(), pts.clone()
    disp = torch.zeros(hp.shape[:2], device=hp.device)
    for b in range(hp.shape[0]):
        idx = torch.nonzero(valid[b] & (kind[b] != 2)).flatten().tolist()
        if not idx:
            continue
        starts = [i for i in idx if nc[b, i] == 1 or i == idx[0]]
        bounds = starts[1:] + [idx[-1] + 1]
        for s, e in zip(starts, bounds):
            members = [i for i in idx if s <= i < e]
            fits = _shift(pts[b, members], kind[b, members])
            if fits is None:  # group larger than the playfield: fit objects individually
                for i in members:
                    shift = _shift(pts[b, [i]], kind[b, [i]])
                    if shift is None and kind[b, i] == 1:
                        before = pts[b, i, 0].clone()
                        pts[b, i] = fold_body(pts[b, i])
                        hp[b, i] = pts[b, i, 0]
                        disp[b, i] += (pts[b, i, 0] - before).norm()
                        shift = _shift(pts[b, [i]], kind[b, [i]])
                    if shift is not None:
                        _apply(hp, pts, disp, b, [i], shift)
            else:
                _apply(hp, pts, disp, b, members, fits)
    return hp, pts, disp


def fold_body(pts):
    """Head into the playfield, then the slider centreline mirrored at the visible-area walls like a billiard
    path. Every segment keeps its length (so the slider's pixel length and timing are unchanged) and every point
    ends inside the visible area. pts [H+1, 2], pts[0] the head."""
    lo_b, hi_b = pts.new_tensor(BODY_LO), pts.new_tensor(BODY_HI)
    head = torch.minimum(torch.maximum(pts[0], pts.new_tensor(HEAD_LO)), pts.new_tensor(HEAD_HI))
    steps = pts[1:] - pts[:-1]
    sign = torch.ones(2, dtype=pts.dtype, device=pts.device)
    out = [head]
    p = head
    for k in range(steps.shape[0]):
        step = steps[k] * sign
        q = p + step
        for ax in range(2):
            if q[ax] > hi_b[ax] or q[ax] < lo_b[ax]:
                sign[ax] = -sign[ax]
                step[ax] = -step[ax]
        q = p + step
        out.append(q)
        p = q
    return torch.stack(out)


def _shift(pts, kind):
    """Smallest translation putting every head in the playfield and every slider body in the visible
    area; None when no single translation satisfies both. pts[:, 0] is each object's head."""
    heads = pts[:, 0]
    lo = pts.new_tensor(HEAD_LO) - heads.min(0).values
    hi = pts.new_tensor(HEAD_HI) - heads.max(0).values
    body = pts[kind == 1].reshape(-1, 2)
    if body.numel():
        lo = torch.maximum(lo, pts.new_tensor(BODY_LO) - body.min(0).values)
        hi = torch.minimum(hi, pts.new_tensor(BODY_HI) - body.max(0).values)
    if (lo > hi).any():
        return None
    return torch.clamp(torch.zeros(2, device=pts.device, dtype=pts.dtype), lo, hi)


def _apply(hp, pts, disp, b, members, shift):
    hp[b, members] += shift
    pts[b, members] += shift
    disp[b, members] += shift.norm()


def from_pixels(hp, path_norm):
    scale = SCALE.to(hp.device, hp.dtype)
    return hp / scale - 1, path_norm


STACK_PX = 3.0          # heads closer than this are an intended stack (doubles / triples)
BODY_STRIDE = 8         # slider-body points checked by declutter: every 8th of the 33 centerline points
SEP_MARGIN_PX = 2.0     # declutter clears circles by this much, so integer export coordinates still clear them
DECLUTTER_HEAD_INSET = 2.0    # px a decluttered head stays inside the playfield
DECLUTTER_BODY_SLACK = 8.0    # px a decluttered slider body may run past the playfield (the median human overshoot)
BURST_BEATS = 0.25      # onsets at most this many beats apart form one burst (double, triple, stream)
BURST_TOL = 0.02        # beats of slack for tick rounding
NEAR_STACK_R = 0.25     # burst neighbours closer than this many circle radii are snapped into an exact stack


def circle_radius(cs):
    return 54.4 - 4.48 * cs


def preempt_ms(ar):
    return np.where(ar < 5, 1200.0 + 600.0 * (5.0 - ar) / 5.0, 1200.0 - 750.0 * (ar - 5.0) / 5.0)


def burst_links(t, beat_ms, live, h=None, exit_=None, sep=None):
    """link[j]: object j continues the burst of j - 1 (both live, onsets at most 1/4 beat apart and, given
    positions, j's head within ``sep`` of j - 1's head or exit: a compact shape).

    Compact doubles, triples and streams are what mappers place as one shape: an exact stack or evenly stepped
    notes between larger jumps. A 1/4 jump (humans: 22-37% of unstacked doubles above 4 radii at 4+ stars) is
    two separate objects.
    """
    n = len(t)
    link = np.zeros(n, bool)
    if beat_ms is not None and n > 1:
        gap = (t[1:] - t[:-1]) / np.maximum(beat_ms[:-1], 1.0)
        link[1:] = (gap <= BURST_BEATS + BURST_TOL) & live[1:] & live[:-1]
        if h is not None:
            d = np.minimum(np.hypot(*(h[1:] - h[:-1]).T), np.hypot(*(h[1:] - exit_[:-1]).T))
            link[1:] &= d < sep
    return link


def declutter(hp, pts, batch, passes: int = 3):
    """Push heads off earlier objects that are still on screen when they fade in.

    A circle drawn over an earlier circle or slider body that is still visible (and that is not the object right
    before it, nor an intended stack) is what players read as clutter; ranked maps rarely do it (val300: 2.8% of
    objects vs 9.5% for G alone). Objects move in bursts (:func:`burst_links`): a compact double, triple or stream
    is one rigid group, so its internal shape (stacks, even steps) is kept and its notes never repel each other. For each
    member m, every earlier object i outside the group with end_i > t_m - preempt(AR), other than the object right
    before the group and the run stacked under it, repels m's head to a centre distance of 2 * radius(CS) + margin
    from i's head and sampled body points; the group moves by the combined push. Objects stacked on a moved one
    follow when stacks are re-imposed, and a group whose first object is stacked on the previous one stays put.
    A move never takes an object further out than it already is or than a tight box (heads 2 px inside the
    playfield, bodies within 8 px of it), so decluttering adds no overshoot and export curve fitting cannot push a
    body out of the legal area. Needs ``time_ms`` / ``end_ms`` in the batch (``beat_ms`` for bursts; without it
    every object is its own group); otherwise a no-op.
    """
    if "time_ms" not in batch:
        return hp, pts, torch.zeros(hp.shape[:2], device=hp.device)
    H_np = hp.detach().float().cpu().numpy().astype(np.float64)
    P_np = pts.detach().float().cpu().numpy().astype(np.float64)
    t_all = batch["time_ms"].float().cpu().numpy().astype(np.float64)
    e_all = batch["end_ms"].float().cpu().numpy().astype(np.float64)
    bms_all = batch["beat_ms"].float().cpu().numpy().astype(np.float64) if "beat_ms" in batch else None
    kind_all = batch["kind"].cpu().numpy()
    stack_all = batch["stack"].cpu().numpy()
    odd_all = (batch["spans"].cpu().numpy() % 2 == 1) if "spans" in batch else np.ones(kind_all.shape, bool)
    valid_all = batch["mask"].cpu().numpy()
    radius = circle_radius(batch["cs"].float().cpu().numpy())
    pre_all = preempt_ms(batch["ar"].float().cpu().numpy())
    moved = np.zeros(H_np.shape[:2])
    centre = np.array([256.0, 192.0])
    head_box = (np.array(HEAD_LO) + DECLUTTER_HEAD_INSET, np.array(HEAD_HI) - DECLUTTER_HEAD_INSET)
    body_box = (np.array(HEAD_LO) - DECLUTTER_BODY_SLACK, np.array(HEAD_HI) + DECLUTTER_BODY_SLACK)
    sub = np.arange(0, P_np.shape[2], BODY_STRIDE)
    for b in range(H_np.shape[0]):
        h, P, t, e, kind = H_np[b], P_np[b], t_all[b], e_all[b], kind_all[b]
        sep, pre = 2.0 * float(radius[b]) + SEP_MARGIN_PX, float(pre_all[b])
        live = valid_all[b] & (kind != 2)
        n = h.shape[0]
        exit_ = np.where(((kind == 1) & odd_all[b])[:, None], P[:, -1], h)
        link = burst_links(t, None if bms_all is None else bms_all[b], live, h, exit_, sep)
        starts = np.flatnonzero(~link)
        ends = np.r_[starts[1:], n]
        # reference points per object: the head, or sampled body points for a slider (padded with the head)
        R = np.where((kind == 1)[:, None, None], P[:, sub], h[:, None, :])
        near = np.zeros(n, bool)                    # j sits on j-1 (a stack): j-1 is part of j's stack run
        near[1:] = np.hypot(*(h[1:] - h[:-1]).T) < STACK_PX
        first = 0
        for a, z in zip(starts, ends):
            if a == 0 or not live[a] or stack_all[b, a] > 0:
                continue
            k = a - 1                                # skip the previous object and anything stacked under it
            while k > 0 and live[k - 1] and near[k]:
                k -= 1
            thr = t[a] - pre
            while first < k and e[first] <= thr:
                first += 1
            if first >= k:
                continue
            members = np.arange(a, z)
            cand = live[first:k] & (e[first:k] > thr)
            if not cand.any():
                continue
            ref_pts, ref_end = R[first:k][cand], e[first:k][cand]
            vis = [ref_end > t[m] - pre for m in members]       # what is still on screen as each member fades in
            for _ in range(passes):
                away = np.zeros(2)
                hit_any = False
                for m, v_m in zip(members, vis):
                    if not v_m.any():
                        continue
                    d = h[m][None] - ref_pts[v_m].reshape(-1, 2)
                    dist = np.hypot(d[:, 0], d[:, 1])
                    hit = dist < sep
                    if not hit.any():
                        continue
                    hit_any = True
                    prev = h[m - 1]
                    for v, r in zip(d[hit], dist[hit]):
                        if r < 1e-3:                 # exactly on top: step sideways from the incoming direction
                            inc = h[m] - prev
                            v = np.array([-inc[1], inc[0]]) if np.hypot(*inc) > 1e-3 else np.array([1.0, 0.0])
                            v = v if np.dot(v, centre - h[m]) >= 0 else -v
                            r = 0.0
                        away += v / max(np.hypot(*v), 1e-6) * (sep - r)
                if not hit_any:
                    break
                step = away / max(1.0, np.hypot(*away) / sep)       # at most one separation per pass
                lo, hi = np.full(2, -np.inf), np.full(2, np.inf)
                for m in members:
                    lo = np.maximum(lo, np.minimum(head_box[0], h[m]) - h[m])
                    hi = np.minimum(hi, np.maximum(head_box[1], h[m]) - h[m])
                    if kind[m] == 1:
                        pmin, pmax = P[m].min(0), P[m].max(0)
                        lo = np.maximum(lo, np.minimum(body_box[0], pmin) - pmin)
                        hi = np.minimum(hi, np.maximum(body_box[1], pmax) - pmax)
                delta = np.clip(step, lo, hi)
                if np.hypot(*delta) < 1e-6:
                    break
                h[members] += delta
                P[members] += delta
                R[members] += delta
                moved[b, members] += np.hypot(*delta)
            if z < n:
                near[z] = np.hypot(*(h[z] - h[z - 1])) < STACK_PX
    dev, dt = hp.device, hp.dtype
    return (torch.as_tensor(H_np, device=dev, dtype=dt), torch.as_tensor(P_np, device=dev, dtype=pts.dtype),
            torch.as_tensor(moved, device=dev, dtype=torch.float32))


def snap_near_stacks(hp, pts, batch):
    """Burst neighbours (onsets at most 1/4 beat apart) whose heads nearly coincide become an exact stack.

    Human doubles are exact stacks or clearly apart; a head a few pixels off the previous object's exit reads as
    a sloppy stack. A live object within NEAR_STACK_R radii of the previous object's exit moves onto it (with its
    slider body). Needs ``time_ms`` and ``beat_ms`` in the batch; otherwise a no-op.
    """
    if "time_ms" not in batch or "beat_ms" not in batch:
        return hp, pts
    hp, pts = hp.clone(), pts.clone()
    ex = exits(hp, pts, batch["spans"])
    t, bms = batch["time_ms"].float(), batch["beat_ms"].float()
    lim = (NEAR_STACK_R * circle_radius(batch["cs"].float()))[:, None]
    live = batch["mask"] & (batch["kind"] != 2)
    gap = (t[:, 1:] - t[:, :-1]) / bms[:, :-1].clamp(min=1.0)
    burst = (gap <= BURST_BEATS + BURST_TOL) & live[:, 1:] & live[:, :-1]
    for i in range(1, hp.shape[1]):
        d = (hp[:, i] - ex[:, i - 1]).norm(dim=-1)
        on = burst[:, i - 1] & (d < lim[:, 0]) & (d > 0)
        if not bool(on.any()):
            continue
        delta = torch.where(on[:, None], ex[:, i - 1] - hp[:, i], torch.zeros_like(hp[:, i]))
        hp[:, i] += delta
        pts[:, i] += delta[:, None]
        ex[:, i] = exits(hp[:, i:i + 1], pts[:, i:i + 1], batch["spans"][:, i:i + 1])[:, 0]
    return hp, pts


@torch.no_grad()
def sample(model, batch, steps: int = 32, project_from: float = 0.7, cfg: float = 1.0,
           generator: torch.Generator | None = None, constrain: bool = True, clear: bool = True,
           style_scale: float = 1.0):
    """Euler sampling (t: 0 noise -> 1 data). Returns head px, path px, pre-projection displacement.
    ``clear`` adds :func:`declutter` to the constraint (needs ``time_ms`` / ``end_ms`` in the batch)."""
    dev = batch["mask"].device
    b, n = batch["mask"].shape
    sm = state_mask(batch).float()
    x = torch.randn(b, n, STATE, device=dev, generator=generator) * sm
    x_sc = torch.zeros_like(x)
    tokens = model.encode(batch)
    total_disp = torch.zeros(b, n, device=dev)
    styled = style_scale != 1.0 and (getattr(model, "n_mappers", 0) or getattr(model, "n_tags", 0))
    cb = _cpu_batch(batch)      # constraints are per-object loops: run them on the CPU, not as tiny GPU kernels
    for i in range(steps):
        t = torch.full((b,), i / steps, device=dev)
        cond = model.condition(batch, t)
        v_c = v = model(x, x_sc, t, tokens, cond, batch)
        if cfg != 1.0:
            cond_u = model.condition(batch, t, keep={k: torch.zeros(b, dtype=torch.bool, device=dev)
                                                     for k in ("stars", "ar", "od", "cs", "hp", "sm", "era")})
            v_u = model(x, x_sc, t, tokens, cond_u, batch)
            v = v_u + cfg * (v - v_u)
        if styled:      # style guidance: move further along (with style - without style)
            v_p = model(x, x_sc, t, tokens, model.condition(batch, t, keep=no_style(b, dev)), batch)
            v = v + (style_scale - 1.0) * (v_c - v_p)
        tf = float(t[0])
        x1 = x + (1 - tf) * v
        if constrain and tf >= project_from:
            x1, disp = _constrain(x1, batch, clear, cb, rounds=1)
            total_disp = torch.maximum(total_disp, disp)
        x1 = x1 * sm
        x_sc = x1
        x0 = (x - tf * x1) / max(1 - tf, 1e-4)
        tn = (i + 1) / steps
        x = ((1 - tn) * x0 + tn * x1) * sm
    head, path = unpack(x)
    path = F.normalize(path.float(), dim=-1)
    hp, pts = to_pixels(head, path, batch["length"])
    pre = hp.clone()
    if constrain:
        hp, pts, disp = _constrain_px(hp, pts, cb, clear, rounds=3)
        total_disp = torch.maximum(total_disp, disp)
    return {"head_px": hp, "path_px": pts, "displacement": total_disp, "head_px_unprojected": pre}


def _stacks(hp, pts, batch):
    """Exact stacks: head = previous head (stack 1) or previous slider exit (stack 2)."""
    hp, pts = hp.clone(), pts.clone()
    ex = exits(hp, pts, batch["spans"])
    st = batch["stack"]
    for i in range(1, hp.shape[1]):
        target = torch.where((st[:, i] == 1)[:, None], hp[:, i - 1], ex[:, i - 1])
        on = (st[:, i] > 0) & batch["mask"][:, i]
        delta = torch.where(on[:, None], target - hp[:, i], torch.zeros_like(target))
        hp[:, i] += delta
        pts[:, i] += delta[:, None]
        ex[:, i] = exits(hp[:, i:i + 1], pts[:, i:i + 1], batch["spans"][:, i:i + 1])[:, 0]
    return hp, pts


_CPU_KEYS = ("kind", "nc", "stack", "spans", "mask", "time_ms", "end_ms", "beat_ms", "cs", "ar")


def _cpu_batch(batch):
    return {k: batch[k].cpu() for k in _CPU_KEYS if k in batch}


def _constrain_px(hp, pts, cb, clear: bool, rounds: int = 3):
    """Stacks (with ``clear``, near-stacks snapped exact), then declutter (objects stacked on a moved one follow)
    alternating with the playfield footprint for up to ``rounds`` rounds, then the footprint. ``cb`` is the batch's
    constraint fields on the CPU."""
    dev, h_dt, p_dt = hp.device, hp.dtype, pts.dtype
    hp, pts = hp.detach().float().cpu(), pts.detach().float().cpu()
    hp, pts = _stacks(hp, pts, cb)
    if clear:
        hp, pts = snap_near_stacks(hp, pts, cb)
    moved = torch.zeros(hp.shape[:2])
    disp = torch.zeros_like(moved)
    for _ in range(rounds if clear else 0):
        hp, pts, d = project_playfield(hp, pts, cb["kind"], cb["nc"], cb["mask"])
        disp = disp + d
        hp, pts, m = declutter(hp, pts, cb)
        hp, pts = _stacks(hp, pts, cb)
        moved = moved + m
        if float(m.max()) == 0.0:
            break
    hp, pts, d = project_playfield(hp, pts, cb["kind"], cb["nc"], cb["mask"])
    return hp.to(dev, h_dt), pts.to(dev, p_dt), (disp + d + moved).to(dev)


def _constrain(x1, batch, clear: bool = True, cb=None, rounds: int = 3):
    head, path = unpack(x1)
    path = F.normalize(path.float(), dim=-1).to(x1.dtype)
    hp, pts = to_pixels(head, path, batch["length"])
    hp, pts, disp = _constrain_px(hp, pts, cb if cb is not None else _cpu_batch(batch), clear, rounds)
    head_n, _ = from_pixels(hp, path)
    return pack(head_n.to(x1.dtype), path), disp
