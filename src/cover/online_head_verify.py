"""Fast online dual-kernel ensemble reward head and async VLM verification."""

import math

import numpy as np

from cover.verify import Terminal


def _unit_float32(feature: np.ndarray) -> np.ndarray:
    vec = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def vlm_prior_from_score(
    score: float,
    threshold: float,
    *,
    z_diff: float | None = None,
    z_threshold: float | None = None,
    scale: float = 1.0,
) -> float:
    """Convert raw VLM score or binary logit margin into a bounded prior in (-1, 1)."""
    denom = max(float(scale), 1e-6)
    if (
        z_diff is not None
        and z_threshold is not None
        and math.isfinite(z_diff)
        and math.isfinite(z_threshold)
    ):
        margin = float(z_diff) - float(z_threshold)
    else:
        margin = float(score) - float(threshold)
    return float(math.tanh(np.clip(margin / denom, -20.0, 20.0)))


class FastDualKernelEnsemble:
    """Bootstrap-weighted regularized dual-ridge ensemble on frozen features."""

    def __init__(
        self,
        k: int = 5,
        lambdas: tuple[float, ...] = (0.02, 0.035, 0.05, 0.08, 0.12),
        novelty_lam: float = 0.05,
        seed: int = 0,
        *,
        kernel: str = "linear",
        rbf_gamma: float | None = None,
        residual_prior_weight: float = 0.0,
        multiscale_eta: float = 3.0,
        max_class_weight_ratio: float | None = None,
    ):
        if len(lambdas) != k:
            raise ValueError("lambdas length must equal k")
        if kernel not in ("linear", "rbf", "multiscale"):
            raise ValueError(f"Unsupported kernel: {kernel}")
        self.k = k
        self.lambdas = np.asarray(lambdas, dtype=np.float64)
        self.novelty_lam = novelty_lam
        self.kernel = kernel
        self.rbf_gamma = rbf_gamma
        self.residual_prior_weight = float(residual_prior_weight)
        self.multiscale_eta = float(multiscale_eta)
        self.max_class_weight_ratio = (
            None if max_class_weight_ratio is None else float(max_class_weight_ratio)
        )
        self.rng = np.random.default_rng(seed)
        self.features: list[np.ndarray] = []
        self.labels: list[int] = []
        self.weights: list[float] = []
        self.boot_weights: list[np.ndarray] = []
        self.priors: list[float] = []
        self.vlm_positives: list[bool] = []
        self.is_audited: list[bool] = []
        self.audit_probs: list[float] = []
        self.E: np.ndarray | None = None
        self._e_sq_norms: np.ndarray | None = None
        self._eff_gamma: float = 1.0 if rbf_gamma is None else float(rbf_gamma)
        self.alphas: np.ndarray | None = None
        self.novelty_inv: np.ndarray | None = None
        self.loo_means: np.ndarray | None = None
        self.loo_stds: np.ndarray | None = None

    def _kernel_matrix(self, E: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return (E @ E.T).astype(np.float64) + 1.0
        E64 = E.astype(np.float64)
        norms = np.sum(E64 * E64, axis=1)
        sq = np.maximum(0.0, norms[:, None] + norms[None, :] - 2.0 * (E64 @ E64.T))
        self._e_sq_norms = norms
        if self.rbf_gamma is None:
            iu = sq[np.triu_indices(len(E64), k=1)]
            pos_d = iu[iu > 1e-12]
            floor = 0.02 if self.kernel == "multiscale" else 0.05
            self._eff_gamma = 1.0 / max(floor, float(np.median(pos_d))) if pos_d.size > 0 else 1.0
        else:
            self._eff_gamma = float(self.rbf_gamma)
        K_rbf = np.exp(-self._eff_gamma * sq)
        if self.kernel == "rbf":
            return K_rbf
        K_lin = (E64 @ E64.T) + 1.0
        eta = self.multiscale_eta
        return (K_lin + eta * K_rbf) / (1.0 + eta)

    def _kernel_vector(self, feat: np.ndarray) -> tuple[np.ndarray, float]:
        if self.kernel == "linear":
            k_vec = (self.E @ feat).astype(np.float64) + 1.0
            k_self = 1.0 + float(np.dot(feat, feat))
            return k_vec, k_self
        x64 = feat.astype(np.float64)
        E64 = self.E.astype(np.float64)
        dot_self = float(np.dot(x64, x64))
        sq_vec = np.maximum(0.0, self._e_sq_norms + dot_self - 2.0 * (E64 @ x64))
        k_rbf = np.exp(-self._eff_gamma * sq_vec)
        if self.kernel == "rbf":
            return k_rbf, 1.0
        k_lin = (E64 @ x64) + 1.0
        k_lin_self = 1.0 + dot_self
        eta = self.multiscale_eta
        return (k_lin + eta * k_rbf) / (1.0 + eta), (k_lin_self + eta * 1.0) / (1.0 + eta)

    def kernel_eval(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        """Evaluate exact PSD kernel matrix K(X, Y) using the ensemble's active kernel & bandwidth."""
        X64 = np.asarray(X, dtype=np.float64)
        Y64 = X64 if Y is None else np.asarray(Y, dtype=np.float64)
        if self.kernel == "linear":
            return (X64 @ Y64.T) + 1.0
        nx = np.sum(X64 * X64, axis=1)
        ny = nx if Y is None else np.sum(Y64 * Y64, axis=1)
        sq = np.maximum(0.0, nx[:, None] + ny[None, :] - 2.0 * (X64 @ Y64.T))
        gamma = float(self._eff_gamma if self.E is not None else (self.rbf_gamma or 1.0))
        K_rbf = np.exp(-gamma * sq)
        if self.kernel == "rbf":
            return K_rbf
        K_lin = (X64 @ Y64.T) + 1.0
        eta = self.multiscale_eta
        return (K_lin + eta * K_rbf) / (1.0 + eta)

    def add_label(
        self,
        feature: np.ndarray,
        label: int,
        *,
        weight: float = 1.0,
        vlm_prior: float = 0.0,
        vlm_positive: bool | None = None,
        is_audited: bool = True,
        audit_prob: float = 1.0,
    ) -> None:
        p = float(audit_prob)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"audit_prob must be finite and > 0.0, got {audit_prob}")
        self.features.append(_unit_float32(feature))
        self.labels.append(int(label))
        self.weights.append(float(weight))
        self.boot_weights.append(self.rng.uniform(0.4, 1.6, size=self.k))
        self.priors.append(float(vlm_prior))
        self.vlm_positives.append(bool(vlm_prior > 0.0) if vlm_positive is None else bool(vlm_positive))
        self.is_audited.append(bool(is_audited))
        self.audit_probs.append(min(1.0, p))
        self._fit()

    def _fit(self) -> None:
        self.E = np.stack(self.features)
        K = self._kernel_matrix(self.E)
        n = len(self.features)
        self.novelty_inv = np.linalg.inv(K + self.novelty_lam * np.eye(n, dtype=np.float64))
        y = np.asarray(self.labels, dtype=np.float64)
        pos = y == 1
        neg = y == 0
        if not (pos.any() and neg.any()):
            self.alphas = None
            self.loo_means = None
            self.loo_stds = None
            return
        w_base = np.asarray(self.weights, dtype=np.float64)
        pos_scale = 0.5 * n / w_base[pos].sum()
        neg_scale = 0.5 * n / w_base[neg].sum()
        if self.max_class_weight_ratio is not None:
            pos_scale = min(self.max_class_weight_ratio, pos_scale)
            neg_scale = min(self.max_class_weight_ratio, neg_scale)
        w_bal = np.where(pos, w_base * pos_scale, w_base * neg_scale)
        boot = np.stack(self.boot_weights)
        y_pm1 = y * 2.0 - 1.0
        prior_arr = np.asarray(self.priors, dtype=np.float64)
        targets = y_pm1 - self.residual_prior_weight * prior_arr
        alphas = np.empty((self.k, n), dtype=np.float64)
        loo_preds = np.empty((self.k, n), dtype=np.float64)
        for j in range(self.k):
            wj = np.maximum(1e-3, w_bal * boot[:, j])
            A = K + np.diag(self.lambdas[j] / wj)
            inv_A = np.linalg.inv(A)
            alpha_j = inv_A @ targets
            alphas[j] = alpha_j
            diag_j = np.maximum(np.diag(inv_A), 1e-12)
            # Closed-form leave-one-out identity invariant to target shifting by prior
            loo_preds[j] = y_pm1 - alpha_j / diag_j
        self.alphas = alphas
        self.loo_means = loo_preds.mean(axis=0)
        self.loo_stds = loo_preds.std(axis=0)

    def predict(self, feature: np.ndarray, *, prior: float = 0.0) -> tuple[float, float, float]:
        if self.E is None or self.novelty_inv is None:
            cold_mean = float(self.residual_prior_weight * prior) if self.residual_prior_weight > 0.0 else -1.0
            return cold_mean, 1.0, 1.0
        feat = _unit_float32(feature)
        k_vec, k_self = self._kernel_vector(feat)
        novelty_var = float(max(0.0, k_self - float(k_vec @ self.novelty_inv @ k_vec)))
        if self.alphas is None:
            return float((self.E @ feat).max()), 1.0, novelty_var
        scores = self.residual_prior_weight * float(prior) + self.alphas @ k_vec
        return float(scores.mean()), float(scores.std()), novelty_var

    def loo_novelty_variances(self) -> np.ndarray:
        """Exact closed-form Leave-One-Out GP predictive variances via Schur complement."""
        if self.novelty_inv is None or len(self.features) < 2:
            return np.empty(0, dtype=np.float64)
        diag = np.maximum(np.diag(self.novelty_inv), 1e-12)
        return np.maximum(0.0, (1.0 / diag) - self.novelty_lam)


class DualSpeedCoVeR:
    """Dual-speed verifier combining a fast online ensemble head and async VLM audit."""

    def __init__(
        self,
        radius: float,
        audit_probability: float,
        *,
        gray_width: float = 0.50,
        gray_probability: float = 1.0,
        pos_margin: float = 0.30,
        neg_margin: float = 0.30,
        lcb_beta: float = 1.5,
        novelty_threshold: float = 0.12,
        adaptive_novelty: bool = True,
        novelty_quantile: float = 0.95,
        novelty_scale: float = 1.15,
        min_novelty_threshold: float = 0.08,
        hard_weight: float = 2.0,
        min_neg: int = 2,
        seed: int = 0,
        kernel: str = "linear",
        rbf_gamma: float | None = None,
        residual_prior_weight: float = 0.0,
        prior_scale: float = 1.0,
        do_no_harm_gate: bool = False,
        gate_min_audited: int = 6,
        gate_min_margin: float = 0.0,
        gate_max_vlm_err_passthrough: float = 0.05,
        gate_allows_restore: bool = False,
        neg_proximity_revoke: bool = False,
        epistemic_kappa: float = 2.0,
        gate_use_ipw: bool = False,
        gate_propensity_floor: float = 0.10,
        conformal_mode: str = "insample",
        require_vlm_pos: bool = False,
        multiscale_eta: float = 3.0,
        max_class_weight_ratio: float | None = None,
        pos_recall_guard_quantile: float | None = None,
    ):
        floor = float(gate_propensity_floor)
        if not math.isfinite(floor) or not (0.0 < floor <= 1.0):
            raise ValueError(f"gate_propensity_floor must be in (0, 1], got {gate_propensity_floor}")
        if conformal_mode not in ("insample", "loo"):
            raise ValueError(f"Unsupported conformal_mode: {conformal_mode}")
        if pos_recall_guard_quantile is not None and not (0.0 <= float(pos_recall_guard_quantile) <= 1.0):
            raise ValueError(f"pos_recall_guard_quantile must be in [0, 1], got {pos_recall_guard_quantile}")
        self.radius = radius
        self.audit_probability = audit_probability
        self.gray_width = gray_width
        self.gray_probability = gray_probability
        self.pos_margin = pos_margin
        self.neg_margin = neg_margin
        self.lcb_beta = lcb_beta
        self.novelty_threshold = novelty_threshold
        self.adaptive_novelty = adaptive_novelty
        self.novelty_quantile = novelty_quantile
        self.novelty_scale = novelty_scale
        self.min_novelty_threshold = min_novelty_threshold
        self.hard_weight = hard_weight
        self.min_neg = min_neg
        self.kernel = kernel
        self.rbf_gamma = rbf_gamma
        self.multiscale_eta = float(multiscale_eta)
        self.max_class_weight_ratio = (
            None if max_class_weight_ratio is None else float(max_class_weight_ratio)
        )
        self.pos_recall_guard_quantile = (
            None if pos_recall_guard_quantile is None else float(pos_recall_guard_quantile)
        )
        self.residual_prior_weight = float(residual_prior_weight)
        self.prior_scale = float(prior_scale)
        self.do_no_harm_gate = bool(do_no_harm_gate)
        self.gate_min_audited = int(gate_min_audited)
        self.gate_min_margin = float(gate_min_margin)
        self.gate_max_vlm_err_passthrough = float(gate_max_vlm_err_passthrough)
        self.gate_allows_restore = bool(gate_allows_restore)
        self.neg_proximity_revoke = bool(neg_proximity_revoke)
        self.epistemic_kappa = float(epistemic_kappa)
        self.gate_use_ipw = bool(gate_use_ipw)
        self.gate_propensity_floor = floor
        self.conformal_mode = conformal_mode
        self.require_vlm_pos = bool(require_vlm_pos)
        self.head = FastDualKernelEnsemble(
            seed=seed,
            kernel=kernel,
            rbf_gamma=rbf_gamma,
            residual_prior_weight=residual_prior_weight,
            multiscale_eta=self.multiscale_eta,
            max_class_weight_ratio=self.max_class_weight_ratio,
        )
        self.terminals: dict[int, Terminal] = {}
        self.hard_negatives = 0
        self.hard_positives = 0
        self.n_pos = 0
        self.n_neg = 0

    @classmethod
    def make_calibrated(
        cls,
        radius: float,
        audit_probability: float = 0.10,
        *,
        seed: int = 0,
        kernel: str = "linear",
        residual_prior_weight: float = 0.0,
        prior_scale: float = 0.5,
        lcb_beta: float = 1.5,
        require_vlm_pos: bool = False,
        conformal_mode: str = "loo",
        **kw,
    ) -> "DualSpeedCoVeR":
        """Construct the calibrated CoVeR reward head (exact LOO conformal + optional VLM residual/veto)."""
        return cls(
            radius,
            audit_probability,
            seed=seed,
            kernel=kernel,
            residual_prior_weight=residual_prior_weight,
            prior_scale=prior_scale,
            lcb_beta=lcb_beta,
            require_vlm_pos=require_vlm_pos,
            conformal_mode=conformal_mode,
            **kw,
        )

    @classmethod
    def make_localized(
        cls,
        radius: float,
        audit_probability: float = 0.10,
        *,
        seed: int = 0,
        multiscale_eta: float = 3.0,
        radius_scale: float = 1.5,
        max_class_weight_ratio: float = 3.0,
        pos_recall_guard_quantile: float = 0.25,
        hard_weight: float = 2.0,
        prior_scale: float = 0.5,
        lcb_beta: float = 1.5,
        conformal_mode: str = "loo",
        **kw,
    ) -> "DualSpeedCoVeR":
        """Construct the localized CoVeR reward head (multiscale linear+RBF kernel + positive-recall conformal guard)."""
        rbf_gamma = 1.0 / max(0.02, 2.0 * float(radius_scale) * float(radius))
        return cls(
            radius,
            audit_probability,
            seed=seed,
            kernel="multiscale",
            rbf_gamma=rbf_gamma,
            multiscale_eta=multiscale_eta,
            max_class_weight_ratio=max_class_weight_ratio,
            pos_recall_guard_quantile=pos_recall_guard_quantile,
            hard_weight=hard_weight,
            prior_scale=prior_scale,
            lcb_beta=lcb_beta,
            conformal_mode=conformal_mode,
            **kw,
        )

    def uses_guarded_mode(self) -> bool:
        return bool(self.residual_prior_weight > 0.0 or self.do_no_harm_gate or self.neg_proximity_revoke)

    def effective_novelty_threshold(self, *, use_pos_min: bool = True) -> float:
        """Adaptive LOO-GP novelty gate, falling back to fixed threshold during cold start."""
        if not self.adaptive_novelty:
            return float(self.novelty_threshold)
        loo = self.head.loo_novelty_variances()
        if loo.size < 5:
            return float(self.novelty_threshold)
        q_all = float(np.quantile(loo, self.novelty_quantile))
        pos_loo = loo[np.asarray(self.head.labels) == 1]
        if use_pos_min and pos_loo.size >= 3:
            q_val = min(q_all, float(np.quantile(pos_loo, self.novelty_quantile)))
        else:
            q_val = q_all
        return float(max(self.min_novelty_threshold, self.novelty_scale * q_val))

    def conformal_threshold(self, *, alpha: float = 0.05, mode: str | None = None) -> float:
        eff_mode = self.conformal_mode if mode is None else mode
        if eff_mode not in ("insample", "loo"):
            raise ValueError(f"Unsupported conformal_mode: {eff_mode}")
        if self.head.alphas is None:
            return 0.15
        if eff_mode == "loo":
            if self.head.loo_means is None or self.head.loo_stds is None:
                return 0.15
            neg_scores = [
                float(self.head.loo_means[i] - self.lcb_beta * self.head.loo_stds[i])
                for i, lbl in enumerate(self.head.labels)
                if lbl == 0
            ]
        else:
            neg_scores = []
            for feat, lbl, prior in zip(self.head.features, self.head.labels, self.head.priors, strict=True):
                if lbl == 0:
                    mean, std, _ = self.head.predict(feat, prior=prior)
                    neg_scores.append(mean - self.lcb_beta * std)
        if len(neg_scores) < 3:
            q = 0.15
        else:
            neg_scores.sort()
            k = min(len(neg_scores), math.ceil((1.0 - alpha) * (len(neg_scores) + 1)))
            q = max(0.0, float(neg_scores[k - 1]))
        if (
            self.pos_recall_guard_quantile is not None
            and self.head.loo_means is not None
            and self.head.loo_stds is not None
        ):
            pos_scores = [
                float(self.head.loo_means[i] - self.lcb_beta * self.head.loo_stds[i])
                for i, lbl in enumerate(self.head.labels)
                if lbl == 1
            ]
            if len(pos_scores) >= 3:
                cap = max(0.0, float(np.quantile(pos_scores, self.pos_recall_guard_quantile)))
                q = min(q, cap)
        return q

    def is_override_active(self) -> tuple[bool, dict]:
        if not self.do_no_harm_gate:
            return True, {"gated": False, "active": True}
        aud = [i for i, flag in enumerate(self.head.is_audited) if flag]
        if (
            self.head.alphas is None
            or self.head.loo_means is None
            or len(aud) < self.gate_min_audited
            or self.n_neg < self.min_neg
        ):
            return False, {
                "gated": True,
                "active": False,
                "n_audited": len(aud),
                "ess": 0.0,
                "ipw": self.gate_use_ipw,
                "reason": "insufficient_data",
            }
        probs = np.array([self.head.audit_probs[i] for i in aud], dtype=np.float64)
        if self.gate_use_ipw:
            eff_p = np.maximum(self.gate_propensity_floor, np.clip(probs, 1e-12, 1.0))
            w = 1.0 / eff_p
            w_sum = float(w.sum())
            ess = float((w_sum * w_sum) / max(float((w * w).sum()), 1e-12))
            if ess < self.gate_min_audited:
                return False, {
                    "gated": True,
                    "active": False,
                    "n_audited": len(aud),
                    "ess": ess,
                    "ipw": True,
                    "reason": "insufficient_ess",
                }
            wn = w / w_sum
        else:
            ess = float(len(aud))
            wn = np.full(len(aud), 1.0 / len(aud), dtype=np.float64)

        y = np.array([self.head.labels[i] for i in aud], dtype=bool)
        y_pm1 = np.where(y, 1.0, -1.0)
        vlm_pred = np.array([self.head.vlm_positives[i] for i in aud], dtype=bool)
        priors = np.array([self.head.priors[i] for i in aud], dtype=np.float64)
        loo_m = self.head.loo_means[aud]
        head_pred = loo_m > 0.0

        vlm_acc = float(np.sum(wn * (vlm_pred == y).astype(np.float64)))
        vlm_err = 1.0 - vlm_acc
        head_loo_acc = float(np.sum(wn * (head_pred == y).astype(np.float64)))
        vlm_brier = float(np.sum(wn * ((y_pm1 - np.clip(priors, -1.0, 1.0)) ** 2)))
        head_loo_brier = float(np.sum(wn * ((y_pm1 - np.clip(loo_m, -1.0, 1.0)) ** 2)))

        vlm_needs_help = vlm_err > self.gate_max_vlm_err_passthrough
        head_improves = (head_loo_acc > vlm_acc + self.gate_min_margin + 1e-12) or (
            head_loo_acc >= vlm_acc + self.gate_min_margin - 1e-12
            and head_loo_brier < vlm_brier - 1e-6
        )
        active = bool(vlm_needs_help and head_improves)
        return active, {
            "gated": True,
            "active": active,
            "n_audited": len(aud),
            "ess": ess,
            "ipw": self.gate_use_ipw,
            "vlm_acc": vlm_acc,
            "head_loo_acc": head_loo_acc,
            "vlm_brier": vlm_brier,
            "head_loo_brier": head_loo_brier,
        }

    def near_confirmed_negative(self, feature: np.ndarray) -> tuple[bool, float, float, float]:
        if self.head.E is None or not any(lbl == 0 for lbl in self.head.labels):
            return False, -1.0, -1.0, float(self.min_novelty_threshold)
        sims = (self.head.E @ _unit_float32(feature)).astype(np.float64)
        labels = np.asarray(self.head.labels)
        max_pos_sim = float(sims[labels == 1].max()) if (labels == 1).any() else -1.0
        max_neg_sim = float(sims[labels == 0].max())
        cd = np.maximum(0.0, 1.0 - (self.head.E @ self.head.E.T).astype(np.float64))
        np.fill_diagonal(cd, np.inf)
        if len(cd) >= 2:
            neg_radius = max(float(self.min_novelty_threshold), float(np.quantile(cd.min(axis=1), 0.90)) * 1.15)
        else:
            neg_radius = float(self.novelty_threshold)
        neg_dist = 1.0 - max_neg_sim
        near_neg = bool((max_neg_sim > max_pos_sim) and (neg_dist <= neg_radius))
        return near_neg, max_pos_sim, max_neg_sim, neg_radius

    def predict_verified(
        self,
        feature: np.ndarray,
        score: float | None = None,
        threshold: float | None = None,
        *,
        vlm_prior: float | None = None,
        vlm_positive: bool | None = None,
        z_diff: float | None = None,
        z_threshold: float | None = None,
        q_conf: float | None = None,
        alpha: float = 0.05,
        allow_restore: bool | None = None,
    ) -> tuple[int, float, str]:
        if vlm_prior is not None:
            prior = float(vlm_prior)
        elif score is not None and threshold is not None:
            prior = vlm_prior_from_score(
                score, threshold, z_diff=z_diff, z_threshold=z_threshold, scale=self.prior_scale
            )
        else:
            prior = 0.0

        if vlm_positive is not None:
            vlm_pos = bool(vlm_positive)
        elif score is not None and threshold is not None:
            vlm_pos = bool(score > threshold)
        else:
            vlm_pos = bool(prior > 0.0)

        if self.head.alphas is None:
            return int(vlm_pos), (0.35 if vlm_pos else 1.0), "cold_vlm"

        active, _ = self.is_override_active()
        if not active:
            return int(vlm_pos), 1.0, "gate_passthrough_vlm"

        if self.require_vlm_pos and not vlm_pos:
            return 0, 1.0, "vlm_neg_veto"

        q_c = self.conformal_threshold(alpha=alpha) if q_conf is None else float(q_conf)
        mean, std, nov = self.head.predict(feature, prior=prior)
        pess = mean - self.lcb_beta * std
        nov_thr = self.effective_novelty_threshold(use_pos_min=not self.neg_proximity_revoke)

        if pess > q_c and nov <= nov_thr:
            if vlm_pos:
                return 1, 1.0, "confident_pos"
            eff_restore = bool(self.gate_allows_restore and active) if allow_restore is None else bool(allow_restore)
            if eff_restore:
                return 1, 1.0, "gated_restore_pos"
            return 0, 1.0, "keep_vlm_neg"

        if vlm_pos:
            if not self.neg_proximity_revoke:
                return 0, 1.0, "conformal_revoke"
            near_neg, _, _, _ = self.near_confirmed_negative(feature)
            if mean <= 0.0 and (near_neg or nov <= nov_thr):
                return 0, 1.0, "neg_prox_revoke"
            w_soft = float(np.clip(math.exp(-self.epistemic_kappa * (std + nov)), 0.15, 0.75))
            return 1, w_soft, "ood_vlm_keep_soft"

        return 0, 1.0, "vlm_neg"

    def predict_online(
        self,
        feature: np.ndarray,
        score: float,
        threshold: float,
        *,
        alpha: float = 0.05,
        q_conf: float | None = None,
    ) -> tuple[int, dict]:
        """Calibrated online reward decision with full diagnostics for novelty-triggered auditing."""
        vlm_pos = bool(float(score) > float(threshold))
        prior = vlm_prior_from_score(float(score), float(threshold), scale=self.prior_scale)
        q_c = self.conformal_threshold(alpha=alpha) if q_conf is None else float(q_conf)
        nov_thr = self.effective_novelty_threshold(use_pos_min=not self.neg_proximity_revoke)

        if self.require_vlm_pos and not vlm_pos:
            return 0, {
                "reason": "vlm_neg_veto",
                "vlm_pos": False,
                "q_conf": float(q_c),
                "nov": 0.0,
                "nov_thr": float(nov_thr),
                "pess": -1.0,
            }

        if self.head.alphas is None:
            return int(vlm_pos), {
                "reason": "cold_vlm",
                "vlm_pos": vlm_pos,
                "q_conf": float(q_c),
                "nov": 1.0,
                "nov_thr": float(nov_thr),
                "pess": float(prior),
            }

        mean, std, nov = self.head.predict(feature, prior=prior)
        pess = float(mean - self.lcb_beta * std)
        if pess > q_c and nov <= nov_thr:
            return 1, {
                "reason": "accept_pos",
                "vlm_pos": vlm_pos,
                "q_conf": float(q_c),
                "nov": float(nov),
                "nov_thr": float(nov_thr),
                "pess": pess,
            }
        reason = "blocked_novel" if nov > nov_thr else "blocked_conformal"
        return 0, {
            "reason": reason,
            "vlm_pos": vlm_pos,
            "q_conf": float(q_c),
            "nov": float(nov),
            "nov_thr": float(nov_thr),
            "pess": pess,
        }

    def add_label(
        self,
        feature: np.ndarray,
        label: int,
        *,
        hard: bool = False,
        vlm_prior: float = 0.0,
        vlm_positive: bool | None = None,
        is_anchor: bool = False,
        audit_prob: float = 1.0,
    ) -> None:
        label = int(label)
        if label == 1:
            self.n_pos += 1
            if hard:
                self.hard_positives += 1
        else:
            self.n_neg += 1
            if hard:
                self.hard_negatives += 1
        self.head.add_label(
            feature,
            label,
            weight=self.hard_weight if hard else 1.0,
            vlm_prior=vlm_prior,
            vlm_positive=vlm_positive,
            is_audited=not is_anchor,
            audit_prob=audit_prob,
        )

    def propose(
        self,
        feature: np.ndarray,
        score: float,
        threshold: float,
        *,
        critic_high: bool = False,
        z_diff: float | None = None,
        z_threshold: float | None = None,
    ) -> tuple[int, float, str]:
        feat = _unit_float32(feature)
        vlm_pos = score > threshold
        prior = vlm_prior_from_score(
            score, threshold, z_diff=z_diff, z_threshold=z_threshold, scale=self.prior_scale
        )
        if self.head.alphas is None or self.n_neg < self.min_neg:
            max_pos_sim = -1.0
            if self.n_pos > 0 and self.head.E is not None:
                pos_mask = np.asarray(self.head.labels) == 1
                max_pos_sim = float((self.head.E[pos_mask] @ feat).max())
            near_pos = (1.0 - max_pos_sim) <= self.radius
            if vlm_pos:
                return 1, 1.0, "cold_vlm"
            if near_pos:
                return 1, self.audit_probability, "cold_anchor"
            if score > threshold - self.gray_width or critic_high:
                return 0, self.gray_probability, "cold_gray"
            return 0, 0.0, ""

        mean, std, novelty = self.head.predict(feat, prior=prior)
        provisional = int(mean > 0.0)
        is_novel = novelty > self.effective_novelty_threshold(use_pos_min=not self.neg_proximity_revoke)
        confident_pos = (mean - self.lcb_beta * std) > self.pos_margin and not is_novel
        confident_neg = (mean + self.lcb_beta * std) < -self.neg_margin and not is_novel

        if provisional == 1:
            if confident_pos and vlm_pos:
                out_rew, out_prob, out_reason = 1, self.audit_probability, "random"
            elif not vlm_pos:
                out_rew, out_prob, out_reason = 1, 1.0, "disagree_vlm_neg"
            else:
                out_rew, out_prob, out_reason = 1, 1.0, ("novel_pos" if is_novel else "uncertain_pos")
        elif not confident_neg:
            out_rew, out_prob, out_reason = 0, self.gray_probability, ("novel_neg" if is_novel else "margin_gray")
        elif critic_high:
            out_rew, out_prob, out_reason = 0, self.gray_probability, "critic_disagree"
        else:
            out_rew, out_prob, out_reason = 0, 0.0, ""

        if self.do_no_harm_gate and not self.is_override_active()[0]:
            suffix = f"{out_reason}_gated" if out_reason else "gated"
            return int(vlm_pos), out_prob, suffix
        return out_rew, out_prob, out_reason

    def decision(self, feature: np.ndarray, vlm_positive: bool) -> tuple[int, float]:
        feat = _unit_float32(feature)
        if self.head.alphas is None:
            if self.n_pos > 0 and self.head.E is not None:
                pos_mask = np.asarray(self.head.labels) == 1
                near_pos = (1.0 - float((self.head.E[pos_mask] @ feat).max())) <= self.radius
                if near_pos:
                    return 1, self.audit_probability
            return 0, 0.0
        mean, _, _ = self.head.predict(feat)
        reward = int(mean > 0.0)
        return reward, (self.audit_probability if reward else 0.0)

    def remember(
        self,
        index: int,
        feature: np.ndarray,
        vlm_positive: bool,
        confirmed_label: int | None,
        *,
        vlm_prior: float = 0.0,
        audit_prob: float = 1.0,
    ) -> None:
        p = float(audit_prob)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"audit_prob must be finite and > 0.0, got {audit_prob}")
        self.terminals[index] = Terminal(
            index, _unit_float32(feature), vlm_positive, confirmed_label, float(vlm_prior), min(1.0, p)
        )

    def history_candidate(self, replay):
        best = None
        best_risk = -math.inf
        for record in self.terminals.values():
            if record.confirmed_label is not None or not replay.rewards[record.index]:
                continue
            if self.head.alphas is not None:
                mean, std, novelty = self.head.predict(record.feature, prior=record.vlm_prior)
                risk = novelty + std - mean
            elif self.head.E is not None:
                risk = 1.0 - float((self.head.E @ record.feature).max())
                if risk <= self.radius:
                    continue
            else:
                risk = 1.0
            if risk > best_risk:
                best = record
                best_risk = risk
        return best

    def confirm_history(self, record: Terminal, label: int, *, audit_prob: float | None = None) -> None:
        if audit_prob is not None:
            p = float(audit_prob)
            if not math.isfinite(p) or p <= 0.0:
                raise ValueError(f"audit_prob must be finite and > 0.0, got {audit_prob}")
            record.audit_prob = min(1.0, p)
        label = int(label)
        record.confirmed_label = label
        self.add_label(
            record.feature,
            label,
            hard=(label == 0),
            vlm_prior=record.vlm_prior,
            vlm_positive=record.vlm_positive,
            is_anchor=False,
            audit_prob=record.audit_prob,
        )

    def relabel(self, replay, *, allow_unverified_increase: bool = False) -> tuple[int, int]:
        revoked = restored = 0
        for record in self.terminals.values():
            if not replay.dones[record.index] and not replay.truncateds[record.index]:
                raise RuntimeError("cannot update a nonterminal transition")
            reward = record.confirmed_label
            if reward is None:
                reward, _ = self.decision(record.feature, record.vlm_positive)
            old = int(replay.rewards[record.index].item())
            if record.confirmed_label is None and reward > old and not allow_unverified_increase:
                continue
            if old != reward:
                replay.rewards[record.index] = reward
                revoked += old
                restored += reward
        return revoked, restored


class OnlineAuditTrigger:
    """Budgeted online verification triggered only on VLM-positive blocked candidates."""

    def __init__(self, *, max_queries: int = 4, min_gap: int = 3):
        self.max_queries = int(max_queries)
        self.min_gap = int(min_gap)
        self.used = 0
        self.last_ep = -10**9
        self.events: list[dict] = []

    def should_query(self, ep: int, *, vlm_pos: bool, issued: int, reason: str = "") -> bool:
        return bool(
            self.used < self.max_queries
            and (int(ep) - self.last_ep) >= self.min_gap
            and bool(vlm_pos)
            and int(issued) == 0
        )

    def confirm(
        self,
        ver: DualSpeedCoVeR,
        ep: int,
        feature: np.ndarray,
        label: int,
        score: float,
        threshold: float,
        *,
        reason: str = "",
        alpha: float = 0.05,
    ) -> dict:
        self.used += 1
        self.last_ep = int(ep)
        lbl = int(label)
        prior = vlm_prior_from_score(float(score), float(threshold), scale=ver.prior_scale)
        ver.add_label(
            feature,
            lbl,
            hard=(lbl == 0),
            vlm_prior=prior,
            vlm_positive=True,
            is_anchor=False,
            audit_prob=1.0,
        )
        ev = {
            "ep": int(ep),
            "label": lbl,
            "reason": str(reason),
            "q_conf_after": float(ver.conformal_threshold(alpha=alpha)),
            "nov_thr_after": float(ver.effective_novelty_threshold(use_pos_min=not ver.neg_proximity_revoke)),
        }
        self.events.append(ev)
        return ev
