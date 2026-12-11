from dataclasses import dataclass

import numpy as np


@dataclass
class Terminal:
    index: int
    feature: np.ndarray
    vlm_positive: bool
    confirmed_label: int | None
    vlm_prior: float = 0.0
    audit_prob: float = 1.0


class VerifiedRewards:
    def __init__(self, radius, audit_probability=0.15, targeted_probability=0.75):
        self.radius = radius
        self.audit_probability = audit_probability
        self.targeted_probability = targeted_probability
        self.features = []
        self.labels = []
        self.terminals = {}

    def add_label(self, feature, label):
        self.features.append(feature)
        self.labels.append(label)

    def decision(self, feature, vlm_positive):
        # Features are unit vectors. Distance retains the spatial layout of the camera images.
        if not self.features:
            return (1, self.targeted_probability) if vlm_positive else (0, 0.0)
        distances = 1 - np.stack(self.features) @ feature
        nearest = int(np.argmin(distances))
        local_labels = {self.labels[i] for i in np.flatnonzero(distances <= self.radius)}
        reward = self.labels[nearest] if len(local_labels) == 1 else int(vlm_positive)
        candidate = vlm_positive or reward == 1
        novel_or_conflicting = len(local_labels) != 1
        probability = 0.0
        if candidate:
            probability = self.targeted_probability if novel_or_conflicting else self.audit_probability
        return reward, probability

    def remember(self, index, feature, vlm_positive, confirmed_label):
        self.terminals[index] = Terminal(index, feature, vlm_positive, confirmed_label)

    def relabel(self, replay, *, allow_unverified_increase=True):
        revoked = restored = 0
        for record in self.terminals.values():
            if not replay.dones[record.index]:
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
