"""Preprocess movement-based features without touching the baseline script.

This utility converts the raw episode CSVs into sequences of movement
features plus relative targets, saving them to pickle files for re-use
by multiple training scripts.

Usage examples
--------------
Generate processed training data (default output path shown)::

    python preprocess_movement.py --train train.csv --out processed_train.pkl

Generate processed test data::

    python preprocess_movement.py --test-meta test.csv --out-test processed_test.pkl

Both flags can be combined in a single run.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def wrap_angle(angle_diff: np.ndarray) -> np.ndarray:
    """Wrap angle differences into [-pi, pi]."""

    return (angle_diff + np.pi) % (2 * np.pi) - np.pi


def build_episode_features(
    g: pd.DataFrame, include_target: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Create movement/angle features for one episode.

    Returns
    -------
    seq:
        Array with shape ``[T, 6]`` consisting of ``dx, dy, speed,
        sin(theta), cos(theta), dtheta``.
    target_rel:
        Relative offset from the last start to the last end (``[2]``) if
        ``include_target`` else ``None``.
    last_start:
        Normalized coordinate (``[2]``) of the last start position to
        reconstruct absolute coordinates later.
    """

    # Normalize coordinates to the 105 x 68 pitch
    sx = g["start_x"].values / 105.0
    sy = g["start_y"].values / 68.0
    ex = g["end_x"].values / 105.0
    ey = g["end_y"].values / 68.0

    coords: List[List[float]] = []
    for i in range(len(g)):
        coords.append([sx[i], sy[i]])
        if i < len(g) - 1:
            coords.append([ex[i], ey[i]])

    coords_arr = np.asarray(coords, dtype="float32")

    deltas = np.zeros_like(coords_arr)
    deltas[1:] = coords_arr[1:] - coords_arr[:-1]

    speed = np.linalg.norm(deltas, axis=1)
    theta = np.arctan2(deltas[:, 1], deltas[:, 0])
    dtheta = np.zeros_like(speed)
    dtheta[1:] = wrap_angle(theta[1:] - theta[:-1])

    seq = np.stack(
        [deltas[:, 0], deltas[:, 1], speed, np.sin(theta), np.cos(theta), dtheta],
        axis=1,
    ).astype("float32")

    last_start = np.array([sx[-1], sy[-1]], dtype="float32")
    target_rel = None
    if include_target:
        target_rel = np.array([ex[-1] - sx[-1], ey[-1] - sy[-1]], dtype="float32")

    return seq, target_rel, last_start


def _process_train(train_path: Path) -> List[Dict[str, np.ndarray]]:
    df = pd.read_csv(train_path)
    df = df.sort_values(["game_episode", "time_seconds"]).reset_index(drop=True)

    results: List[Dict[str, np.ndarray]] = []
    for game_episode, g in df.groupby("game_episode"):
        g = g.reset_index(drop=True)
        if len(g) < 2:
            continue

        seq, target_rel, last_start = build_episode_features(g, include_target=True)
        results.append(
            {
                "game_episode": game_episode,
                "sequence": seq,
                "target_rel": target_rel,
                "last_start": last_start,
                "length": len(seq),
            }
        )

    return results


def _process_test(test_meta_path: Path) -> List[Dict[str, np.ndarray]]:
    meta = pd.read_csv(test_meta_path)

    results: List[Dict[str, np.ndarray]] = []
    for _, row in meta.iterrows():
        g = pd.read_csv(row["path"]).sort_values("time_seconds").reset_index(drop=True)
        seq, _, last_start = build_episode_features(g, include_target=False)
        results.append(
            {
                "game_episode": row["game_episode"],
                "sequence": seq,
                "last_start": last_start,
                "length": len(seq),
                "path": row["path"],
            }
        )

    return results


def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute movement features.")
    parser.add_argument("--train", type=Path, help="Path to train.csv", default=None)
    parser.add_argument("--test-meta", type=Path, help="Path to test.csv", default=None)
    parser.add_argument("--out", type=Path, default=Path("processed_train.pkl"))
    parser.add_argument(
        "--out-test", type=Path, default=Path("processed_test.pkl"),
        help="Output pickle for processed test features.",
    )
    args = parser.parse_args()

    if args.train is not None:
        train_results = _process_train(args.train)
        save_pickle(train_results, args.out)
        print(f"Saved {len(train_results)} training episodes to {args.out}")

    if args.test_meta is not None:
        test_results = _process_test(args.test_meta)
        save_pickle(test_results, args.out_test)
        print(f"Saved {len(test_results)} test episodes to {args.out_test}")

    if args.train is None and args.test_meta is None:
        raise SystemExit("No input provided. Use --train and/or --test-meta.")