"""OOD temperature-inflated VLM perplexity gate for human-in-the-loop reward auditing."""

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.lerobot_types import TransitionKey
from lerobot.rewards.topreward.processor_topreward import (
    TOPREWARD_FEATURE_PREFIX,
    TOPREWARD_VLM_INPUT_KEYS,
)

from cover.online_head_verify import DualSpeedCoVeR
from cover.usb_perception import VIDEO_KEY


def binary_ppl(margin: float, temperature: float = 1.0) -> float:
    """Compute binary token perplexity in [1.0, 2.0] from a logit margin and temperature."""
    m = float(np.clip(margin / max(temperature, 1e-6), -60.0, 60.0))
    p = 1.0 / (1.0 + math.exp(-m))
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    h = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
    return float(math.exp(h))


def margin_for_ppl(target_ppl: float) -> float:
    """Invert binary_ppl(m, 1.0) on m >= 0 via bisection."""
    if target_ppl <= 1.0:
        return 15.0
    if target_ppl >= 2.0:
        return 0.0
    lo, hi = 0.0, 15.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if binary_ppl(mid, 1.0) > target_ppl:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


@torch.inference_mode()
def extract_vlm_logits(scorer, video: np.ndarray, instruction: str) -> dict[str, float]:
    """Run one VLM forward pass and extract TOPReward score plus decision-token logits/perplexity."""
    frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
    obs = scorer.encoder({
        TransitionKey.OBSERVATION: {VIDEO_KEY: frames},
        TransitionKey.COMPLEMENTARY_DATA: {"task": instruction},
    })[TransitionKey.OBSERVATION]

    device = next(scorer.model.parameters()).device
    inp = {
        key: obs[f"{TOPREWARD_FEATURE_PREFIX}{key}"].to(device)
        if hasattr(obs[f"{TOPREWARD_FEATURE_PREFIX}{key}"], "to")
        else obs[f"{TOPREWARD_FEATURE_PREFIX}{key}"]
        for key in TOPREWARD_VLM_INPUT_KEYS
        if f"{TOPREWARD_FEATURE_PREFIX}{key}" in obs
    }
    inp["logits_to_keep"] = 2

    scorer._last_pooler_output = None
    out = scorer.model.model(**inp)
    vec = out.logits[0, -2, :].float()

    tok_ids = getattr(scorer, "_ppl_token_ids", None)
    if tok_ids is None:
        tok = scorer.encoder._processor.tokenizer
        tok_ids = {
            "tid_true": tok.encode(" True", add_special_tokens=False)[0],
            "tid_false": tok.encode(" False", add_special_tokens=False)[0],
            "tid_true_bare": tok.encode("True", add_special_tokens=False)[0],
            "tid_false_bare": tok.encode("False", add_special_tokens=False)[0],
            "eos_id": tok.eos_token_id,
        }
        scorer._ppl_token_ids = tok_ids

    tid_true = tok_ids["tid_true"]
    tid_false = tok_ids["tid_false"]
    tid_true_bare = tok_ids["tid_true_bare"]
    tid_false_bare = tok_ids["tid_false_bare"]
    eos_id = tok_ids["eos_id"]

    score = float(F.log_softmax(vec, dim=-1)[tid_true].item())
    z_true = float(vec[tid_true].item())
    z_false = float(vec[tid_false].item())
    z_diff = z_true - z_false
    z_true_bare = float(vec[tid_true_bare].item())
    z_false_bare = float(vec[tid_false_bare].item())
    ppl_bin = binary_ppl(z_diff, temperature=1.0)

    vec_no_eos = vec.clone()
    if eos_id is not None:
        vec_no_eos[eos_id] = -1e9
    lp_ne = F.log_softmax(vec_no_eos, dim=-1)
    p_ne = lp_ne.exp()
    h_ne = float(-(p_ne * lp_ne).sum().item())
    ppl_non_eos = float(math.exp(min(h_ne, 20.0)))

    return {
        "score": score,
        "z_true": z_true,
        "z_false": z_false,
        "z_diff": z_diff,
        "z_true_bare": z_true_bare,
        "z_false_bare": z_false_bare,
        "ppl_bin": ppl_bin,
        "ppl_non_eos": ppl_non_eos,
    }


@dataclass
class OODPerplexityGate:
    """Query gate using OOD temperature-inflated VLM perplexity, optional head fusion, and dynamic theta."""

    t0: float = 1.0
    ood_lambda: float = 4.0
    tau_init: float = 1.65
    target_rate: float = 0.25
    tau_lr: float = 0.12
    tau_min: float = 1.10
    tau_max: float = 1.99
    theta_lr: float = 0.55
    theta_min: float = 1e-4
    theta_max: float = 10.0
    use_ood: bool = True
    use_relevance_gate: bool = False
    fuse_head: bool = False
    dynamic_tau: bool = False
    head_scale: float = 2.5
    cold_gray_width: float = 0.50

    def __post_init__(self) -> None:
        self.theta = margin_for_ppl(self.tau_init)
        self.tau = binary_ppl(self.theta, 1.0)

    def evaluate(
        self,
        verifier: DualSpeedCoVeR,
        feat: np.ndarray,
        score: float,
        vlm_thr: float,
        z_diff: float,
        *,
        critic_high: bool = False,
    ) -> dict:
        vlm_pos = bool(score > vlm_thr)
        mean, std, novelty = verifier.head.predict(feat)
        nov_thr = verifier.effective_novelty_threshold()
        d_norm = max(0.0, float(novelty) / max(float(nov_thr), 1e-6))

        head_ready = (verifier.head.alphas is not None) and (verifier.n_neg >= verifier.min_neg)
        near_pos = False
        if head_ready:
            prov = int(mean > 0.0)
        else:
            max_pos_sim = -1.0
            if verifier.n_pos > 0 and verifier.head.E is not None:
                pos_mask = np.asarray(verifier.head.labels) == 1
                if pos_mask.any():
                    feat_u = np.asarray(feat, dtype=np.float32).reshape(-1)
                    feat_u = feat_u / max(float(np.linalg.norm(feat_u)), 1e-12)
                    max_pos_sim = float((verifier.head.E[pos_mask] @ feat_u).max())
            near_pos = (1.0 - max_pos_sim) <= verifier.radius
            prov = int(vlm_pos or near_pos)

        temp = self.t0 * (1.0 + self.ood_lambda * d_norm) if self.use_ood else self.t0

        margin = float(z_diff)
        if self.fuse_head and head_ready:
            w_id = 1.0 / (1.0 + d_norm * d_norm)
            z_head = float(np.clip(self.head_scale * (mean / max(std, 0.20)), -8.0, 8.0))
            margin = (1.0 - w_id) * float(z_diff) + w_id * z_head

        eff_margin = abs(margin) / max(temp, 1e-6)
        ppl_raw = binary_ppl(z_diff, temperature=1.0)
        ppl_eff = binary_ppl(margin, temperature=temp)

        if not self.use_relevance_gate:
            relevant = True
        elif not head_ready:
            relevant = bool(vlm_pos or near_pos or (score > vlm_thr - self.cold_gray_width) or critic_high)
        else:
            confident_neg = (mean + verifier.lcb_beta * std) < -verifier.neg_margin and d_norm <= 1.0
            confident_pos = (mean - verifier.lcb_beta * std) > verifier.pos_margin and d_norm <= 1.0 and vlm_pos
            relevant = bool(
                (not confident_neg and not confident_pos)
                or (vlm_pos and prov == 0)
                or (not vlm_pos and prov == 1)
                or critic_high
            )

        want_query = bool(relevant and (eff_margin < self.theta))
        return {
            "prov": prov,
            "want_query": want_query,
            "relevant": relevant,
            "ppl_raw": ppl_raw,
            "ppl_eff": ppl_eff,
            "eff_margin": eff_margin,
            "temp": temp,
            "d_norm": d_norm,
            "tau": self.tau,
            "theta": self.theta,
            "mean": float(mean),
            "std": float(std),
            "novelty": float(novelty),
        }

    def observe_step(self, queried: bool) -> None:
        if self.dynamic_tau:
            self.theta = float(
                np.clip(
                    self.theta * math.exp(-self.theta_lr * (float(queried) - self.target_rate)),
                    self.theta_min,
                    self.theta_max,
                )
            )
            self.tau = binary_ppl(self.theta, 1.0)
