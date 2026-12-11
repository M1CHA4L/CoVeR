import math

import numpy as np

from cover.verify import VerifiedRewards


class OnlineFalsePositiveRisk:
    def __init__(self, threshold, *, target, step, audit_floor, delta=0.05, fn_step=0.0):
        self.threshold = threshold
        self.target = target
        self.step = step
        self.fn_step = fn_step
        self.audit_floor = audit_floor
        self.delta = delta
        self.provisional = 0
        self.unsupported = 0
        self.detected = 0
        self.fn_detected = 0
        self.weighted_false = 0.0
        self.issued = 0
        self.issued_unverified = 0

    def safe_release(self, provisional, label):
        if label is not None:
            return label
        # Every unaudited positive can be wrong. Use only verified positives as credits.
        within_target = self.issued_unverified + 1 <= self.target * (self.issued + 1)
        return int(provisional and within_target)

    def observe(self, *, accepted, probability, label, issued, vlm_positive=None):
        self.issued += issued
        self.issued_unverified += int(issued and label is None)
        if not accepted:
            if label == 1 and self.fn_step > 0.0:
                self.fn_detected += 1
                self.threshold -= self.fn_step
            return
        if label == 1 and vlm_positive is False and self.fn_step > 0.0:
            self.fn_detected += 1
            self.threshold -= self.fn_step
        self.provisional += 1
        if probability == 0:
            self.unsupported += 1
            return
        if not self.audit_floor <= probability <= 1:
            raise ValueError("nonzero propensity must meet the audit floor")
        detected = int(label == 0)
        estimate = detected / probability
        self.detected += detected
        self.weighted_false += estimate
        self.threshold += self.step * (estimate - self.target)

    def issued_upper(self):
        if not self.issued:
            return None
        # For each audit-supported false positive, E[rho**B] <= 1-p_min+p_min*rho.
        # Ville's inequality bounds the cumulative provisional errors simultaneously.
        rho = 0.1
        rate = -math.log1p(-self.audit_floor * (1 - rho))
        upper = (math.log(1 / self.delta) - self.detected * math.log(rho)) / rate
        unresolved = max(0.0, upper - self.detected) + self.unsupported
        return min(self.issued_unverified, unresolved) / self.issued


class RiskAwareRewards(VerifiedRewards):
    def __init__(self, radius, audit_probability, gray_width=0.25, gray_probability=1.0):
        super().__init__(radius, audit_probability=audit_probability, targeted_probability=1.0)
        self.gray_width = gray_width
        self.gray_probability = gray_probability

    def _neighborhood(self, feature):
        if not self.features:
            return set(), math.inf
        distances = np.maximum(0.0, 1 - np.stack(self.features) @ feature)
        local = {self.labels[i] for i in np.flatnonzero(distances <= self.radius)}
        return local, float(distances.min())

    def decision(self, feature, vlm_positive):
        labels, _ = self._neighborhood(feature)
        reward = int(0 not in labels and (1 in labels or vlm_positive))
        probability = 0.0
        if reward or vlm_positive:
            probability = self.audit_probability if labels else 1.0
        return reward, probability

    def propose(self, feature, score, threshold, *, critic_high: bool = False):
        labels, _ = self._neighborhood(feature)
        vlm_positive = score > threshold
        reward = int(0 not in labels and (1 in labels or vlm_positive))
        if reward or vlm_positive:
            if not labels:
                return reward, 1.0, "novel"
            return reward, self.audit_probability, "random"
        if score > threshold - self.gray_width or critic_high:
            if not labels:
                return 0, self.gray_probability, "gray_novel"
            return 0, 0.0, ""
        return 0, 0.0, ""

    def history_candidate(self, replay):
        best = None
        best_distance = self.radius
        for record in self.terminals.values():
            if record.confirmed_label is not None or not replay.rewards[record.index]:
                continue
            _, distance = self._neighborhood(record.feature)
            if distance > best_distance:
                best = record
                best_distance = distance
        return best

    def confirm_history(self, record, label):
        record.confirmed_label = label
        self.add_label(record.feature, label)

    def relabel(self, replay):
        return super().relabel(replay, allow_unverified_increase=False)
