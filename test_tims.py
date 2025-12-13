import os
import random
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from types import SimpleNamespace

from TimesNet import TimesBlock
from layers.Embed import DataEmbedding

BATCH_SIZE = 128
EPOCHS = 30
LR = 3e-4
D_MODEL = 128
D_FF = 256
TOP_K = 3
NUM_KERNELS = 4
WEIGHT_DECAY = 1e-3
GRAD_CLIP_NORM = 1.0
RECENT_WINDOW = 32  # last N events to consider; adjust if you want a longer/shorter tail
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
print("Using device:", DEVICE)

train_path = "./train.csv"
if not os.path.exists(train_path):
    # Fallback for local quick runs
    train_path = "./train_short.csv"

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
    # 최근 이벤트만으로도 현재 공 상태를 설명할 수 있어 tail window만 사용
    if len(seq) > RECENT_WINDOW:
        seq = seq[-RECENT_WINDOW:]
    target = np.array([ex[-1], ey[-1]], dtype="float32")  # 마지막 행 end_x, end_y

    episodes.append(seq)
    targets.append(target)

MAX_SEQ_LEN = max(len(seq) for seq in episodes)
print("에피소드 수 : ", len(episodes))
print("최대 시퀀스 길이 :", MAX_SEQ_LEN)
print("사용 tail window 길이 :", RECENT_WINDOW)


class EpisodeDataset(Dataset):
    def __init__(self, episodes, targets):
        self.episodes = episodes
        self.targets = targets

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        seq = torch.tensor(self.episodes[idx])  # [T, 2]
        tgt = torch.tensor(self.targets[idx])  # [2]
        length = seq.size(0)
        return seq, length, tgt


def collate_fn(batch):
    seqs, lengths, tgts = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)
    padded = pad_sequence(seqs, batch_first=True)  # [B, T, 2]

    if padded.size(1) < MAX_SEQ_LEN:
        pad_size = MAX_SEQ_LEN - padded.size(1)
        padding = torch.zeros(padded.size(0), pad_size, padded.size(2))
        padded = torch.cat([padded, padding], dim=1)

    tgts = torch.stack(tgts, dim=0)  # [B, 2]
    return padded, lengths, tgts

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

class TimesNetBaseline(nn.Module):
    def __init__(
        self,
        input_dim=2,
        d_model=D_MODEL,
        d_ff=D_FF,
        e_layers=3,
        top_k=TOP_K,
        num_kernels=NUM_KERNELS,
        seq_len=MAX_SEQ_LEN,
    ):
        super().__init__()
        self.seq_len = seq_len
        config = SimpleNamespace(
            seq_len=seq_len,
            pred_len=0,
            top_k=top_k,
            d_model=d_model,
            d_ff=d_ff,
            num_kernels=num_kernels,
        )

        self.embedding = DataEmbedding(
            c_in=input_dim, d_model=d_model, embed_type="fixed", freq="h", dropout=0.2
        )
        self.blocks = nn.ModuleList([TimesBlock(config) for _ in range(e_layers)])
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(d_model, 2)

    def forward(self, x, lengths):
        # x: [B, T, 2], lengths: [B]
        if x.size(1) < self.seq_len:
            pad_len = self.seq_len - x.size(1)
            padding = torch.zeros(x.size(0), pad_len, x.size(2), device=x.device, dtype=x.dtype)
            x = torch.cat([x, padding], dim=1)
        elif x.size(1) > self.seq_len:
            x = x[:, : self.seq_len, :]

        enc_out = self.embedding(x, None)
        for block in self.blocks:
            enc_out = self.layer_norm(block(self.dropout(enc_out)))

        last_indices = torch.clamp(lengths - 1, min=0, max=self.seq_len - 1)
        last_repr = enc_out[torch.arange(enc_out.size(0)), last_indices]
        out = self.fc(last_repr)
        return out


model = TimesNetBaseline().to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=3
)

best_dist = float("inf")
best_model_state = model.state_dict()
best_epoch = 0

for epoch in range(1, EPOCHS + 1):
    # --- Train ---
    model.train()
    total_loss = 0.0

    for X, lengths, y in tqdm(train_loader):
        X, lengths, y = X.to(DEVICE), lengths.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        pred = model(X, lengths)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item() * X.size(0)

    train_loss = total_loss / len(train_loader.dataset)

    # --- Valid: 평균 유클리드 거리 ---
    model.eval()
    dists = []

    with torch.no_grad():
        for X, lengths, y in tqdm(valid_loader):
            X, lengths, y = X.to(DEVICE), lengths.to(DEVICE), y.to(DEVICE)
            pred = model(X, lengths)

            pred_np = pred.cpu().numpy()
            true_np = y.cpu().numpy()

            pred_x = pred_np[:, 0] * 105.0
            pred_y = pred_np[:, 1] * 68.0
            true_x = true_np[:, 0] * 105.0
            true_y = true_np[:, 1] * 68.0

            dist = np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
            dists.append(dist)

    mean_dist = np.concatenate(dists).mean()  # 평균 유클리드 거리
    scheduler.step(mean_dist)

    print(
        f"[Epoch {epoch}] "
        f"train_loss={train_loss:.4f} | "
        f"valid_mean_dist={mean_dist:.4f} | "
        f"lr={optimizer.param_groups[0]['lr']:.5f}"
    )

    # ----- BEST MODEL 업데이트 -----
    if mean_dist < best_dist:
        best_dist = mean_dist
        best_epoch = epoch
        best_model_state = model.state_dict().copy()
        print(f" --> Best model updated! (dist={best_dist:.4f})")



print(f"Best epoch: {best_epoch} with mean dist {best_dist:.4f}")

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
    if len(seq) > RECENT_WINDOW:
        seq = seq[-RECENT_WINDOW:]

    x = torch.tensor(seq).unsqueeze(0).to(DEVICE)      # [1, T, 2]
    length = torch.tensor([seq.shape[0]]).to(DEVICE)   # [1]

    with torch.no_grad():
        pred = model(x, length).cpu().numpy()[0]       # [2], 정규화 좌표

    preds_x.append(pred[0] * 105.0)
    preds_y.append(pred[1] * 68.0)
print("Inference Done.")


submission["end_x"] = preds_x
submission["end_y"] = preds_y
submission[["game_episode", "end_x", "end_y"]].to_csv("./baseline_submit.csv", index=False)
print("Saved: baseline_submit.csv")