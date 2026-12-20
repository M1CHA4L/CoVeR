"""Train or serve a frozen HIL-SERL reward classifier, in its native JAX environment.

Set PYTHONPATH to hil-serl/serl_launcher, and install the ImageNet weights in
~/.serl/resnet10_params.pkl. Only the two RGB views cross the inference pipe.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time

import jax
import numpy as np
import optax
from flax import serialization
from serl_launcher.networks import reward_classifier
from serl_launcher.vision.data_augmentations import batched_random_crop

KEYS = ("front", "side")
STEPS = 150
BATCH = 256
SHAPE = (128, 256, 3)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def views(x):
    if x.dtype != np.uint8 or x.shape[1:] != SHAPE:
        raise ValueError("Bad input to visual reward classifier")
    return {k: np.ascontiguousarray(v[:, None]) for k, v in zip(KEYS, np.split(x, 2, axis=2))}


def initialize():
    if not Path("~/.serl/resnet10_params.pkl").expanduser().is_file():
        raise FileNotFoundError("Expected local ~/.serl/resnet10_params.pkl")
    rng, _ = jax.random.split(jax.random.PRNGKey(0))
    rng, key = jax.random.split(rng)
    with contextlib.redirect_stdout(sys.stderr):
        model = reward_classifier.create_classifier(key, views(np.zeros((1, *SHAPE), np.uint8)), list(KEYS))
    return rng, model


@jax.jit
def train_step(state, obs, labels, crop_key, dropout_key):
    aug = {k: batched_random_crop(v, crop_key, padding=4, num_batch_dims=2) for k, v in obs.items()}

    def loss(params):
        logits = state.apply_fn({"params": params}, aug, rngs={"dropout": dropout_key}, train=True)
        return optax.sigmoid_binary_cross_entropy(logits, labels[:, None]).mean()

    value, grads = jax.value_and_grad(loss)(state.params)
    return state.apply_gradients(grads=grads), value


@jax.jit
def predict(state, obs):
    return state.apply_fn({"params": state.params}, obs, train=False).reshape(-1)


def fit(root, dataset, init):
    t0 = time.monotonic()
    meta = json.loads(dataset.with_suffix(".json").read_text())
    if meta["sha256"] != digest(dataset):
        raise ValueError("Dataset hash mismatch")
    with np.load(dataset, allow_pickle=False) as f:
        x, y = f["x"], f["y"]
    indices = [np.flatnonzero(y == label) for label in (1, 0)]
    if not all(map(len, indices)):
        raise ValueError("Both classes are needed")
    sampler = np.random.default_rng(0)
    rng, state = init
    for step in range(1, STEPS + 1):
        idx = np.concatenate([sampler.choice(group, BATCH//2) for group in indices])
        rng, crop_key = jax.random.split(rng)
        rng, drop_key = jax.random.split(rng)
        state, loss = train_step(state, views(x[idx]), y[idx], crop_key, drop_key)
        if step in (1, 3, 10) or step % 25 == 0:
            print(dataset.stem, step, float(loss), round(time.monotonic()-t0, 1), flush=True)

    logits = np.asarray(predict(state, views(x)))
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite classifier output")
    model_file = root / "models" / dataset.name
    model_file.parent.mkdir(exist_ok=True, parents=True)
    np.savez(model_file, params=np.frombuffer(serialization.to_bytes(state.params), dtype=np.uint8))
    stats = dict(data=meta, model_sha256=digest(model_file), train_acc=float(np.mean((logits > 0) == y)),
                 train_seconds=time.monotonic()-t0, steps=STEPS, batch=BATCH, seed=0, threshold_logit=0,
                 weight_sha256=digest(Path("~/.serl/resnet10_params.pkl").expanduser()),
                 classifier_sha256=digest(reward_classifier.__file__), worker_sha256=digest(__file__))
    model_file.with_suffix(".json").write_text(json.dumps(stats, indent=2)+"\n")
    print(dataset.stem, "train accuracy", stats["train_acc"], flush=True)


def serve(model_file, init):
    _, state = init
    stats = json.loads(model_file.with_suffix(".json").read_text())
    if stats["model_sha256"] != digest(model_file) or stats["classifier_sha256"] != digest(reward_classifier.__file__):
        raise ValueError("Classifier integrity failure")
    with np.load(model_file, allow_pickle=False) as f:
        state = state.replace(params=serialization.from_bytes(state.params, f["params"].tobytes()))
    while True:
        frame = sys.stdin.buffer.read(int(np.prod(SHAPE)))
        if not frame:
            break
        image = np.frombuffer(frame, np.uint8).reshape((1, *SHAPE))
        print(float(predict(state, views(image))[0]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "serve"))
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    init = initialize()
    if args.mode == "train":
        for dataset in args.files:
            fit(dataset.parent.parent, dataset, init)
    else:
        if len(args.files) != 1:
            parser.error("Serve needs a single checkpoint")
        serve(args.files[0], init)


if __name__ == "__main__":
    main()
