import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

from DLinear import Model as DLinearModel

# --- Hyperparameters ---
# Larger batch sizes help stabilize the simple DLinear forecaster without incurring huge memory costs.
BATCH_SIZE = 128
# Slightly longer training to let the cosine schedule decay effectively.
EPOCHS = 100
# Conservative learning rate that pairs well with cosine annealing.
LR = 5e-4
# Light regularization to reduce overfitting on short sequences.
WEIGHT_DECAY = 1e-5
# Minimal LR floor for the cosine schedule.
LR_MIN = 1e-5
# Clip exploding gradients from outlier sequences.
MAX_GRAD_NORM = 5.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)


df = pd.read_csv("./train.csv")
df = df.sort_values(["game_episode", "time_seconds"]).reset_index(drop=True)

episodes = []
targets = []

for _, g in tqdm(df.groupby("game_episode")):
    g = g.reset_index(drop=True)
    if len(g) < 2:
        continue

    # 정규화된 좌표 준비
    sx = g["start_x"].values / 105.0
    sy = g["start_y"].values / 68.0
    ex = g["end_x"].values / 105.0
    ey = g["end_y"].values / 68.0

    coords = []
    for i in range(len(g)):
        # 항상 start는 들어감
        coords.append([sx[i], sy[i]])
        # 마지막 행 이전까지만 end를 넣음 (마지막 end는 타깃이므로)
        if i < len(g) - 1:
            coords.append([ex[i], ey[i]])

    seq = np.array(coords, dtype="float32")  # [T, 2]
    target = np.array([ex[-1], ey[-1]], dtype="float32")  # 마지막 행 end_x, end_y

    episodes.append(seq)
    targets.append(target)

MAX_SEQ_LEN = max(len(seq) for seq in episodes)
print("에피소드 수 : ", len(episodes))
print("최대 입력 길이 :", MAX_SEQ_LEN)


class EpisodeDataset(Dataset):
    def __init__(self, episodes, targets):
        self.episodes = episodes
        self.targets = targets

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        seq = torch.tensor(self.episodes[idx])  # [T, 2]
        tgt = torch.tensor(self.targets[idx])   # [2]
        length = seq.size(0)
        return seq, length, tgt


def collate_fn(batch):
    seqs, lengths, tgts = zip(*batch)
    processed = []
    masks = []
    for seq, length in zip(seqs, lengths):
        pad_len = MAX_SEQ_LEN - seq.size(0)
        if pad_len > 0:
            pad_value = torch.zeros(pad_len, seq.size(1))
            seq = torch.cat([seq, pad_value], dim=0)
        mask = torch.zeros(MAX_SEQ_LEN, dtype=torch.float32)
        mask[:length] = 1.0
        processed.append(seq)
        masks.append(mask)

    processed = torch.stack(processed, dim=0)  # [B, MAX_SEQ_LEN, 2]
    masks = torch.stack(masks, dim=0)          # [B, MAX_SEQ_LEN]
    lengths = torch.tensor(lengths, dtype=torch.long)
    tgts = torch.stack(tgts, dim=0)            # [B, 2]
    return processed, masks, tgts


# 에피소드 단위 train / valid split
idx_train, idx_valid = train_test_split(
    np.arange(len(episodes)), test_size=0.2, random_state=42
)

episodes_train = [episodes[i] for i in idx_train]
targets_train = [targets[i] for i in idx_train]
episodes_valid = [episodes[i] for i in idx_valid]
targets_valid = [targets[i] for i in idx_valid]

train_loader = DataLoader(
    EpisodeDataset(episodes_train, targets_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
)

valid_loader = DataLoader(
    EpisodeDataset(episodes_valid, targets_valid),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
)

print("train episodes:", len(episodes_train), "valid episodes:", len(episodes_valid))


class SimpleConfig:
    def __init__(self, seq_len, pred_len, enc_in, moving_avg=3):
        self.task_name = "short_term_forecast"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.moving_avg = moving_avg


configs = SimpleConfig(seq_len=MAX_SEQ_LEN, pred_len=1, enc_in=2)
model = DLinearModel(configs).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=LR_MIN
)

best_dist = float("inf")
best_model_state = model.state_dict()

for epoch in range(1, EPOCHS + 1):
    # --- Train ---
    model.train()
    total_loss = 0.0

    for X, mask, y in tqdm(train_loader):
        X, mask, y = X.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        pred_seq = model(X, None, None, None, mask=mask)  # [B, pred_len, 2]
        pred = pred_seq[:, -1, :]
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()

        total_loss += loss.item() * X.size(0)

    train_loss = total_loss / len(train_loader.dataset)
    scheduler.step()

    # --- Valid: 평균 유클리드 거리 ---
    model.eval()
    dists = []

    with torch.no_grad():
        for X, mask, y in tqdm(valid_loader):
            X, mask, y = X.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
            pred_seq = model(X, None, None, None, mask=mask)
            pred = pred_seq[:, -1, :]

            pred_np = pred.cpu().numpy()
            true_np = y.cpu().numpy()

            pred_x = pred_np[:, 0] * 105.0
            pred_y = pred_np[:, 1] * 68.0
            true_x = true_np[:, 0] * 105.0
            true_y = true_np[:, 1] * 68.0

            dist = np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
            dists.append(dist)

        all_dist = np.concatenate(dists)  # shape: [num_valid_episodes]

        mean_dist = all_dist.mean()
        median_dist = np.median(all_dist)
        p90_dist = np.percentile(all_dist, 90)

        print(
            f"[Epoch {epoch}] "
            f"train_loss={train_loss:.4f} | "
            f"valid_mean_dist={mean_dist:.4f} | "
            f"valid_median_dist={median_dist:.4f} | "
            f"valid_p90_dist={p90_dist:.4f}"
        )

    # ----- BEST MODEL 업데이트 -----
    if mean_dist < best_dist:
        best_dist = mean_dist
        best_model_state = model.state_dict()
        print(f" --> Best model updated! (dist={best_dist:.4f})")


# Best Model Load
model.load_state_dict(best_model_state)
model.eval()

test_meta = pd.read_csv("./test.csv")
submission = pd.read_csv("./sample_submission.csv")

submission = submission.merge(test_meta, on="game_episode", how="left")

preds_x, preds_y = [], []

for _, row in tqdm(submission.iterrows(), total=len(submission)):
    g = pd.read_csv(row["path"]).sort_values("time_seconds").reset_index(drop=True)
    # 정규화된 좌표 준비
    sx = g["start_x"].values / 105.0
    sy = g["start_y"].values / 68.0
    ex = g["end_x"].values / 105.0
    ey = g["end_y"].values / 68.0

    coords = []
    for i in range(len(g)):
        # start는 항상 존재하므로 그대로 사용
        coords.append([sx[i], sy[i]])
        # 마지막 행은 end_x가 NaN이므로 자동으로 제외됨
        if i < len(g) - 1:
            coords.append([ex[i], ey[i]])

    seq = np.array(coords, dtype="float32")  # [T, 2]
    pad_len = MAX_SEQ_LEN - seq.shape[0]
    mask = np.zeros(MAX_SEQ_LEN, dtype="float32")
    mask[: seq.shape[0]] = 1.0
    if pad_len > 0:
        pad_value = np.zeros((pad_len, seq.shape[1]), dtype="float32")
        seq = np.concatenate([seq, pad_value], axis=0)

    x = torch.tensor(seq).unsqueeze(0).to(DEVICE)  # [1, MAX_SEQ_LEN, 2]
    x_mask = torch.tensor(mask).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(x, None, None, None, mask=x_mask).cpu().numpy()[0, -1]  # [2], 정규화 좌표

    preds_x.append(pred[0] * 105.0)
    preds_y.append(pred[1] * 68.0)
print("Inference Done.")

submission["end_x"] = preds_x
submission["end_y"] = preds_y
submission[["game_episode", "end_x", "end_y"]].to_csv("./baseline_submit.csv", index=False)
print("Saved: baseline_submit.csv")