import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from iTransformer import Model

BATCH_SIZE = 64
EPOCHS = 40
LR = 1e-4
WEIGHT_DECAY = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# ---- Data Loading ----
train_path = "./train.csv" if os.path.exists("./train.csv") else "./train_short.csv"
df = pd.read_csv(train_path)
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
    ex = g["end_x"].values   / 105.0
    ey = g["end_y"].values   / 68.0

    coords = []
    for i in range(len(g)):
        # 항상 start는 들어감
        coords.append([sx[i], sy[i]])
        # 마지막 행 이전까지만 end를 넣음 (마지막 end는 타깃이므로)
        if i < len(g) - 1:
            coords.append([ex[i], ey[i]])

    seq = np.array(coords, dtype="float32")        # [T, 2]
    target = np.array([ex[-1], ey[-1]], dtype="float32")  # 마지막 행 end_x, end_y

    episodes.append(seq)
    targets.append(target)

print("에피소드 수 : ", len(episodes))
MAX_SEQ_LEN = max(seq.shape[0] for seq in episodes)
CONTEXT_LEN = min(60, MAX_SEQ_LEN)
print("최대 시퀀스 길이:", MAX_SEQ_LEN, "| 사용 컨텍스트 길이:", CONTEXT_LEN)

class EpisodeDataset(Dataset):
    def __init__(self, episodes, targets):
        self.episodes = episodes
        self.targets = targets

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        seq = torch.tensor(self.episodes[idx])   # [T, 2]
        tgt = torch.tensor(self.targets[idx])    # [2]
        return seq, tgt


def pad_with_last(seqs):
    padded = []
    for seq in seqs:
        if seq.size(0) > CONTEXT_LEN:
            seq = seq[-CONTEXT_LEN:]
        if seq.size(0) < CONTEXT_LEN:
            pad_len = CONTEXT_LEN - seq.size(0)
            pad_val = seq[-1:].expand(pad_len, -1)
            padded_seq = torch.cat([seq, pad_val], dim=0)
        else:
            padded_seq = seq
        padded.append(padded_seq)
    return torch.stack(padded, dim=0)


def collate_fn(batch):
    seqs, tgts = zip(*batch)
    padded = pad_with_last(seqs)
    tgts = torch.stack(tgts, dim=0)                # [B, 2]
    return padded, tgts

# 에피소드 단위 train / valid split
idx_train, idx_valid = train_test_split(
    np.arange(len(episodes)), test_size=0.2, random_state=42
)

episodes_train = [episodes[i] for i in idx_train]
targets_train  = [targets[i]  for i in idx_train]
episodes_valid = [episodes[i] for i in idx_valid]
targets_valid  = [targets[i]  for i in idx_valid]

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

class ITransformerConfig:
    def __init__(
        self,
        seq_len,
        pred_len=1,
        d_model=128,
        n_heads=8,
        d_ff=256,
        e_layers=3,
        factor=3,
        dropout=0.1,
        activation="gelu",
    ):
        self.task_name = "long_term_forecast"
        self.seq_len = seq_len
        self.label_len = 0
        self.pred_len = pred_len
        self.enc_in = 2
        self.dec_in = 2
        self.c_out = 2
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.e_layers = e_layers
        self.factor = factor
        self.dropout = dropout
        self.embed = "timeF"
        self.freq = "h"
        self.activation = activation
        self.num_class = 0


class ITransformerRegressor(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        configs = ITransformerConfig(seq_len=seq_len)
        self.core = Model(configs)

    def forward(self, x):
        # x: [B, seq_len, 2]
        out = self.core(x, None, None, None)  # [B, pred_len, 2]
        return out[:, -1, :]


model = ITransformerRegressor(seq_len=CONTEXT_LEN).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scale_tensor = torch.tensor([105.0, 68.0], device=DEVICE)

best_dist = float("inf")
best_model_state = None

for epoch in range(1, EPOCHS + 1):
    # --- Train ---
    model.train()
    total_loss = 0.0

    for X, y in tqdm(train_loader):
        X, y = X.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        pred = model(X)
        mse_loss = criterion(pred, y)
        dist_loss = torch.sqrt(((pred - y) * scale_tensor) ** 2).sum(dim=1).mean() / 100.0
        loss = mse_loss + 0.1 * dist_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * X.size(0)

    train_loss = total_loss / len(train_loader.dataset)

    # --- Valid: 평균 유클리드 거리 ---
    model.eval()
    dists = []

    with torch.no_grad():
        for X, y in tqdm(valid_loader):
            X, y = X.to(DEVICE), y.to(DEVICE)
            pred = model(X)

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
        best_model_state = model.state_dict().copy()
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

    x_seq = torch.tensor(seq)  # [T, 2]
    x = pad_with_last([x_seq]).to(DEVICE)

    with torch.no_grad():
        pred = model(x).cpu().numpy()[0]       # [2], 정규화 좌표

    preds_x.append(pred[0] * 105.0)
    preds_y.append(pred[1] * 68.0)
print("Inference Done.")


submission["end_x"] = preds_x
submission["end_y"] = preds_y
submission[["game_episode", "end_x", "end_y"]].to_csv("./baseline_submit.csv", index=False)
print("Saved: baseline_submit.csv")