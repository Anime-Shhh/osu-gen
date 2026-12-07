"""[R] Rhythm: masked discrete diffusion over beat tokens (one token per beat).

State per beat: ``pattern`` (which of the 24 slots hold onsets, from a learned-
free vocabulary of human patterns), then per onset k < popcount(pattern) the
attributes kind / duration class / spans / new-combo / stack, and the beat's
slider-velocity class. Attributes are only revealed after their pattern.
Audio enters as features sampled at the 24 slot times of each beat (own conv
front end on 5 ms features), so a 1/4 double is an explicit token, not a peak.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import Backbone, ConvFrontend, FourierScalar, gather_frames, no_style, style_condition

ATTRS = ("kind", "dur", "spans", "nc", "stack")


class RhythmModel(nn.Module):
    def __init__(self, patterns: list[int], K: int, n_dur: int, n_sv: int, *, spinner_beats: int = 32,
                 d: int = 512, depth: int = 12, heads: int = 8, audio_dim: int = 130, slot_dim: int = 32,
                 frontend_width: int = 192, attr_dim: int = 64, cond_dim: int = 256, dropout: float = 0.1,
                 n_mappers: int = 0, n_tags: int = 0):
        super().__init__()
        masks = torch.tensor([0] + list(patterns), dtype=torch.long)
        bits = ((masks[:, None] >> torch.arange(24)) & 1).bool()
        self.register_buffer("pattern_bits", bits, persistent=False)          # [P, 24]
        self.register_buffer("pattern_pop", bits.sum(1), persistent=False)    # [P]
        self.P, self.K = len(masks), K
        self.sizes = {"kind": 3, "dur": n_dur + spinner_beats, "spans": 32, "nc": 2, "stack": 3}
        self.n_dur = n_dur                                                    # slider classes; spinner lengths follow
        self.n_sv = n_sv
        self.frontend = ConvFrontend(audio_dim, frontend_width, slot_dim, depth=5)
        self.audio_in = nn.Sequential(nn.Linear(24 * slot_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.audio_null = nn.Parameter(torch.zeros(d))
        self.pattern_embed = nn.Embedding(self.P + 1, d)                      # + MASK
        self.attr_embed = nn.ModuleDict({k: nn.Embedding(n + 2, attr_dim) for k, n in self.sizes.items()})  # + NA, MASK
        self.k_embed = nn.Parameter(torch.randn(K, attr_dim) * 0.02)
        self.attr_in = nn.Linear(K * attr_dim, d)
        self.sv_embed = nn.Embedding(n_sv + 2, d)                             # + NA, MASK
        self.bim_embed = nn.Embedding(17, d)                                  # 16 = unknown/dropped
        self.valid_in = nn.Linear(24, d)
        self.cond_scalars = nn.ModuleDict({k: FourierScalar(cond_dim) for k in ("stars", "ar", "od", "cs", "hp", "bpm")})
        self.era_embed = nn.Embedding(10, cond_dim)                           # 9 buckets + null
        # Mapper style (0 = unknown/none). Zero-initialised, so a model fine-tuned from a checkpoint without it
        # starts out exactly as that checkpoint.
        self.n_mappers = n_mappers
        if n_mappers:
            self.mapper_embed = nn.Embedding(n_mappers + 1, cond_dim)
            nn.init.zeros_(self.mapper_embed.weight)
        self.n_tags = n_tags                                                  # voted style tags, summed; 0 = padding
        if n_tags:
            self.tag_embed = nn.Embedding(n_tags + 1, cond_dim, padding_idx=0)
            nn.init.zeros_(self.tag_embed.weight)
        self.backbone = Backbone(d, depth, heads, cond_dim, dropout, rope_base=1000.0)
        self.out_pattern = nn.Linear(d, self.P)
        self.out_attr = nn.Linear(d, K * sum(self.sizes.values()))
        self.out_sv = nn.Linear(d, n_sv)
        self.out_sal = nn.Linear(d, 24)

    # ids for special tokens
    def mask_id(self, name: str) -> int:
        return {"pattern": self.P, "sv": self.n_sv + 1}.get(name, self.sizes.get(name, 0) + 1)

    def na_id(self, name: str) -> int:
        return self.n_sv if name == "sv" else self.sizes[name]

    def encode_audio(self, audio, slot_pos):
        feats = self.frontend(audio)                                          # [B, T, slot_dim]
        g = gather_frames(feats, slot_pos)                                    # [B, L, 24, slot_dim]
        return self.audio_in(g.flatten(2))

    def condition(self, batch, keep: dict[str, torch.Tensor] | None = None):
        keep = keep or {}
        scaled = {"stars": batch["stars"] / 10, "ar": batch["ar"] / 10, "od": batch["od"] / 10,
                  "cs": batch["cs"] / 10, "hp": batch["hp"] / 10,
                  "bpm": torch.log2(batch["bpm"].clamp(30, 480) / 30) / 4}
        c = sum(self.cond_scalars[k](v, keep.get(k)) for k, v in scaled.items())
        era = batch["era"].clamp(0, 8)
        if "era" in keep:
            era = torch.where(keep["era"], era, torch.full_like(era, 9))
        return c + self.era_embed(era) + style_condition(self, batch, keep, era)

    def forward(self, state, audio_emb, audio_keep, cond, batch, bim_keep=None):
        """state: pattern [B,L], attrs [B,L,K,5], sv [B,L] (ids incl. NA/MASK)."""
        b, l = state["pattern"].shape
        a = torch.where(audio_keep[:, None, None], audio_emb, self.audio_null.to(audio_emb.dtype))
        attr = sum(self.attr_embed[name](state["attrs"][..., j]) for j, name in enumerate(ATTRS)) + self.k_embed
        bim = batch["bim"].clamp(0, 15)
        if bim_keep is not None:
            bim = torch.where(bim_keep[:, None], bim, torch.full_like(bim, 16))
        h = (a + self.pattern_embed(state["pattern"]) + self.attr_in(attr.flatten(2)) + self.sv_embed(state["sv"])
             + self.bim_embed(bim) + self.valid_in(batch["valid"].float()))
        h = self.backbone(h, cond, batch["beat_pos"], batch["mask"])
        attr_logits = self.out_attr(h).view(b, l, self.K, -1)
        split = torch.split(attr_logits, list(self.sizes.values()), dim=-1)
        out = {"pattern": self.out_pattern(h), "sv": self.out_sv(h), "salience": self.out_sal(h)}
        out.update({name: split[j] for j, name in enumerate(ATTRS)})
        # Patterns that place onsets outside a partial beat are impossible.
        bad = (self.pattern_bits[None, None] & ~batch["valid"][:, :, None, :]).any(-1)   # [B, L, P]
        out["pattern"] = out["pattern"].masked_fill(bad, -1e4)
        return out

    # ------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, batch, steps: int = 48, cfg: float = 1.5, temperature: float = 1.0,
               generator: torch.Generator | None = None, pattern_temperature: float | None = None,
               slider_bias: float = 0.0, style_scale: float = 1.0):
        """Masked-diffusion sampling that only shows the network states the training data can produce.

        In training targets a circle's ``dur`` / ``spans`` and the SV of a beat without a slider are N/A, so a
        real value there means "slider". The heads have no N/A class, so these attributes are revealed only
        after what they depend on is visible in the state:

            pattern -> kind, new combo, stack -> dur, spans (given the onset's kind) -> SV (given the beat's kinds)

        Circles get N/A dur and spans, spinners N/A spans, and beats without a slider N/A SV. ``dur`` is drawn
        from the slider classes for a slider and from the spinner lengths for a spinner. A dependent attribute
        waits for a step whose forward pass already saw its parent; a final pass resolves whatever is left.

        ``slider_bias`` is added to the slider logit of ``kind`` when kinds are drawn. The network is calibrated
        under training corruption (mean P(slider) 0.450 vs 0.451 true on held-out crops), but from its own samples
        it draws fewer sliders than humans place (0.41 on human patterns, 0.37 on its own), so inference shifts it.

        ``style_scale`` > 1 strengthens the mapper / tag inputs (guidance between the prediction with and without
        them); 1 uses them as trained.
        """
        dev = batch["mask"].device
        b, l = batch["mask"].shape
        K = self.K
        KIND, DUR, SPANS, NC, STACK = (ATTRS.index(n) for n in ATTRS)
        emb = self.encode_audio(batch["audio"], batch["slot_pos"])
        cond = self.condition(batch)
        styled = style_scale != 1.0 and (getattr(self, "n_mappers", 0) or getattr(self, "n_tags", 0))
        cond_plain = self.condition(batch, no_style(b, dev)) if styled else None
        on = torch.ones(b, dtype=torch.bool, device=dev)
        state = {"pattern": torch.full((b, l), self.mask_id("pattern"), device=dev, dtype=torch.long),
                 "attrs": torch.stack([torch.full((b, l, K), self.mask_id(n), device=dev, dtype=torch.long)
                                       for n in ATTRS], -1),
                 "sv": torch.full((b, l), self.mask_id("sv"), device=dev, dtype=torch.long)}
        p_masked = batch["mask"].clone()
        a_masked = batch["mask"][:, :, None, None].expand(b, l, K, len(ATTRS)).clone()
        s_masked = batch["mask"].clone()
        logp = {"sv": torch.zeros(b, l, self.n_sv, device=dev)}
        kk = torch.arange(K, device=dev)
        is_slider_dur = torch.arange(self.sizes["dur"], device=dev) < self.n_dur
        pattern_t = temperature if pattern_temperature is None else pattern_temperature

        def draw(logits, temp=temperature):
            probs = F.softmax(logits.float() / temp, -1)
            flat = probs.reshape(-1, probs.shape[-1])
            return torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])

        def coin(shape, p):
            return torch.rand(shape, generator=generator, device=dev) < p

        def forward():
            out_c = self(state, emb, on, cond, batch)
            out = out_c
            if cfg != 1.0:
                out_u = self(state, emb, ~on, cond, batch)
                out = {k: out_u[k] + cfg * (out_c[k] - out_u[k]) for k in out_c}
            if styled:     # style guidance: move further along (with style - without style)
                out_p = self(state, emb, on, cond_plain, batch)
                out = {k: out[k] + (style_scale - 1.0) * (out_c[k] - out_p[k]) for k in out}
            return out

        def put(j, where, values):
            state["attrs"][..., j] = torch.where(where, values, state["attrs"][..., j])
            a_masked[..., j] &= ~where

        def advance(out, reveal: float, force: bool):
            # what this step's forward pass saw: dependents may only be drawn given these
            kind_seen = ~a_masked[..., KIND]
            kind_was = state["attrs"][..., KIND].clone()
            exists_was = (~p_masked & batch["mask"])[..., None] & \
                (kk[None, None] < self.pattern_pop[state["pattern"].clamp(max=self.P - 1)][..., None])
            # 1. patterns
            rev = p_masked & (coin((b, l), reveal) | force)
            state["pattern"] = torch.where(rev, draw(out["pattern"], pattern_t), state["pattern"])
            p_masked.copy_(p_masked & ~rev)
            known = ~p_masked & batch["mask"]
            pc = self.pattern_pop[state["pattern"].clamp(max=self.P - 1)]
            exists = known[..., None] & (kk[None, None] < pc[..., None])                       # [B, L, K]
            for j, name in enumerate(ATTRS):                     # onsets the pattern does not have: N/A
                put(j, known[..., None] & ~exists & a_masked[..., j], torch.full_like(state["attrs"][..., j], self.na_id(name)))
            # 2. kind, new combo, stack
            for j in (KIND, NC, STACK):
                logits = out[ATTRS[j]]
                if j == KIND and slider_bias:
                    logits = logits.float() + logits.new_tensor([0.0, slider_bias, 0.0], dtype=torch.float32)
                put(j, exists & a_masked[..., j] & (coin((b, l, K), reveal) | force), draw(logits))
            # 3. dur / spans, given a kind the network has already seen
            seen = exists_was & kind_seen
            slider, spinner, circle = seen & (kind_was == 1), seen & (kind_was == 2), seen & (kind_was == 0)
            na_dur = torch.full_like(state["attrs"][..., DUR], self.na_id("dur"))
            na_spans = torch.full_like(state["attrs"][..., SPANS], self.na_id("spans"))
            put(DUR, circle & a_masked[..., DUR], na_dur)
            put(SPANS, (circle | spinner) & a_masked[..., SPANS], na_spans)
            go = coin((b, l, K), reveal) | force
            d_slider = draw(out["dur"].masked_fill(~is_slider_dur, -1e4))
            d_spinner = draw(out["dur"].masked_fill(is_slider_dur, -1e4))
            put(DUR, slider & a_masked[..., DUR] & go, d_slider)
            put(DUR, spinner & a_masked[..., DUR] & go, d_spinner)
            put(SPANS, slider & a_masked[..., SPANS] & (coin((b, l, K), reveal) | force), draw(out["spans"]))
            # 4. SV, once every onset of the beat had a visible kind (beats without a slider get N/A)
            ready = (~p_masked & batch["mask"]) & ~(exists_was & ~kind_seen).any(-1) & (exists_was.any(-1) | (pc == 0))
            has_slider = (exists_was & kind_seen & (kind_was == 1)).any(-1)
            na_sv = s_masked & ready & ~has_slider
            state["sv"] = torch.where(na_sv, torch.full_like(state["sv"], self.na_id("sv")), state["sv"])
            rs = s_masked & ready & has_slider & (coin((b, l), reveal) | force)
            logp["sv"] = torch.where(rs[..., None], F.log_softmax(out["sv"].float(), -1), logp["sv"])
            state["sv"] = torch.where(rs, draw(out["sv"]), state["sv"])
            s_masked.copy_(s_masked & ~na_sv & ~rs)

        for s in range(steps):
            t_now, t_next = 1 - s / steps, 1 - (s + 1) / steps
            advance(forward(), (t_now - t_next) / t_now, s == steps - 1)
        for _ in range(3):           # dependents whose parent was revealed on the last step
            if not (p_masked.any() or a_masked.any() or s_masked.any()):
                break
            advance(forward(), 1.0, True)
        return state, logp
