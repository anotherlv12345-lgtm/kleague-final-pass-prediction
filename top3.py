import os
import gc
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm  # 진행률 표시를 위해 추가

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OrdinalEncoder
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

# ====================================================
# Configuration
# ====================================================
DATA_DIR = "open_track1"
SEED = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3 

K = 4
X_MAX, Y_MAX = 105.0, 68.0
CLIP_OUTPUT = True

SUB_NAME = f"submission_tabpfnV16_2stage_residual_K{K}.csv"

# ====================================================
# Seeding
# ====================================================
def seed_everything(seed=SEED):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# ====================================================
# Metrics
# ====================================================
def euclid_np(pred_xy, true_xy):
    return float(np.mean(np.sqrt(((pred_xy - true_xy) ** 2).sum(axis=1))))

# ====================================================
# Feature Engineering Helpers
# ====================================================
def add_basic_feats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize coordinates
    df["start_x_norm"] = df["start_x"] / X_MAX
    df["start_y_norm"] = df["start_y"] / Y_MAX
    df["end_x_norm"]   = df["end_x"]   / X_MAX
    df["end_y_norm"]   = df["end_y"]   / Y_MAX

    df["dx_norm"] = (df["end_x"] - df["start_x"]) / X_MAX
    df["dy_norm"] = (df["end_y"] - df["start_y"]) / Y_MAX

    dist = np.sqrt(df["dx_norm"].values**2 + df["dy_norm"].values**2)
    df["dist_norm"] = dist

    ang = np.arctan2(df["dy_norm"].values, df["dx_norm"].values)
    df["sin_angle"] = np.sin(ang)
    df["cos_angle"] = np.cos(ang)

    df["time_norm"] = df["time_seconds"] / 3600.0
    return df

def add_opponent_team_id(df: pd.DataFrame, team_col="team_id_enc_t0") -> pd.DataFrame:
    df = df.copy()
    
    # Map game_id to unique teams
    game_teams_map = df.groupby("game_id")[team_col].unique().to_dict()
    
    def get_opp(row):
        g_id = row["game_id"]
        t_id = row[team_col]
        
        teams = game_teams_map.get(g_id, [])
        
        if len(teams) == 2:
            return teams[0] if teams[0] != t_id else teams[1]
        else:
            return -1

    df["opponent_team_id"] = df.apply(get_opp, axis=1)
    return df

def add_target_encoding(X_train, y_dx_train, y_dy_train, X_val, X_test, col_name="player_id_enc_t0"):
    # Target encoding with mean dx/dy
    df_stat = X_train[[col_name]].copy()
    df_stat["target_dx"] = y_dx_train
    df_stat["target_dy"] = y_dy_train
    
    stats = df_stat.groupby(col_name).agg({
        "target_dx": "mean",
        "target_dy": "mean"
    }).reset_index()
    
    stats.columns = [col_name, f"{col_name}_mean_dx", f"{col_name}_mean_dy"]
    
    global_mean_dx = y_dx_train.mean()
    global_mean_dy = y_dy_train.mean()
    
    X_train_out = X_train.merge(stats, on=col_name, how="left")
    X_val_out   = X_val.merge(stats, on=col_name, how="left")
    X_test_out  = X_test.merge(stats, on=col_name, how="left")
    
    cols = [f"{col_name}_mean_dx", f"{col_name}_mean_dy"]
    
    # Fill missing values with global mean
    for df in [X_train_out, X_val_out, X_test_out]:
        df[cols[0]] = df[cols[0]].fillna(global_mean_dx)
        df[cols[1]] = df[cols[1]].fillna(global_mean_dy)
        
    return X_train_out, X_val_out, X_test_out

# ====================================================
# Dataset Builder
# ====================================================
def build_wide_for_episode(g: pd.DataFrame, is_train: bool, K: int):
    """
    Constructs features for the current step (t0) using history (t1...tK).
    """
    g = g.sort_values(["action_id", "time_seconds"]).reset_index(drop=True)
    L = len(g)
    if L <= 0:
        return None

    last = L - 1

    # Targets
    if is_train:
        ex = g.loc[last, "end_x"]
        ey = g.loc[last, "end_y"]
        sx0 = g.loc[last, "start_x"]
        sy0 = g.loc[last, "start_y"]
        if pd.isna(ex) or pd.isna(ey) or pd.isna(sx0) or pd.isna(sy0):
            return None
        y_dx = float(ex - sx0)
        y_dy = float(ey - sy0)

    # Calculate time differences
    time_norm = g["time_norm"].values
    dt = np.diff(time_norm, prepend=time_norm[0])
    dt = np.where(np.isfinite(dt), dt, 0.0)
    dt[0] = 0.0
    
    duration = np.append(dt[1:], 0.0)
    g["proc_speed"] = g["dist_norm"] / (duration + 1e-4)

    NUM_BASE = [
        "start_x_norm", "start_y_norm",
        "end_x_norm", "end_y_norm",
        "dx_norm", "dy_norm",
        "dist_norm", "sin_angle", "cos_angle",
        "time_norm", "proc_speed",
    ]
    CAT_BASE = ["type_name_enc", "result_name_enc", "team_id_enc", "player_id_enc", "is_home_int"]

    PAD_NUM = 0.0
    PAD_CAT = -1

    feat = {}

    # Episode-level features
    feat["ep_len"] = L
    feat["ep_time_span_norm"] = (g["time_seconds"].iloc[-1] - g["time_seconds"].iloc[0]) / 3600.0

    # Progress from start
    sx_first = float(g["start_x"].iloc[0])
    sy_first = float(g["start_y"].iloc[0])
    sx0 = float(g["start_x"].iloc[last])
    sy0 = float(g["start_y"].iloc[last])

    feat["x_progress_from_start_norm"] = (sx0 - sx_first) / X_MAX
    feat["y_progress_from_start_norm"] = (sy0 - sy_first) / Y_MAX
    feat["time_from_start_norm"] = (float(g["time_seconds"].iloc[last]) - float(g["time_seconds"].iloc[0])) / 3600.0

    # Historical stats
    idxs_hist = [last - i for i in range(1, K+1) if (last - i) >= 0]
    if len(idxs_hist) > 0:
        dist_hist = g.loc[idxs_hist, "dist_norm"].astype(float).values
        dt_hist = dt[idxs_hist]
        feat["dist_hist_mean"] = float(np.mean(dist_hist))
        feat["dt_hist_mean"] = float(np.mean(dt_hist)) if len(dt_hist) else 0.0
    else:
        feat["dist_hist_mean"] = 0.0
        feat["dt_hist_mean"] = 0.0

    # Wide format construction (t0..tK)
    for i in range(K+1):
        tname = f"t{i}"
        idx = last - i

        if idx < 0:
            for c in NUM_BASE:
                feat[f"{c}_{tname}"] = PAD_NUM
            feat[f"dt_norm_{tname}"] = PAD_NUM
            for c in CAT_BASE:
                feat[f"{c}_{tname}"] = PAD_CAT
            feat[f"mask_{tname}"] = 0
            continue

        row = g.iloc[idx]
        for c in NUM_BASE:
            v = row.get(c, np.nan)
            if pd.isna(v):
                v = PAD_NUM
            feat[f"{c}_{tname}"] = float(v)

        feat[f"dt_norm_{tname}"] = float(dt[idx]) if idx < len(dt) else 0.0

        for c in CAT_BASE:
            v = row.get(c, np.nan)
            if pd.isna(v):
                v = PAD_CAT
            feat[f"{c}_{tname}"] = int(v)

        feat[f"mask_{tname}"] = 1

    # Prevent leakage: remove t0 end-based features
    leak_cols_t0 = ["end_x_norm", "end_y_norm", "dx_norm", "dy_norm", "dist_norm", "sin_angle", "cos_angle", "proc_speed"]
    for c in leak_cols_t0:
        feat[f"{c}_t0"] = 0.0

    # Keep raw start coordinates for decoding
    feat["start_x_t0"] = float(g.loc[last, "start_x"])
    feat["start_y_t0"] = float(g.loc[last, "start_y"])

    if is_train:
        return feat, y_dx, y_dy
    else:
        return feat

def build_wide_dataset(df: pd.DataFrame, is_train: bool, K: int):
    rows = []
    ydxs, ydys = [], []

    for ep, g in df.groupby("game_episode", sort=False):
        out = build_wide_for_episode(g, is_train=is_train, K=K)
        if out is None:
            continue

        if is_train:
            feat, ydx, ydy = out
            ydxs.append(ydx)
            ydys.append(ydy)
        else:
            feat = out

        feat["game_episode"] = ep
        feat["game_id"] = int(g["game_id"].iloc[0])
        rows.append(feat)

    X = pd.DataFrame(rows)
    if is_train:
        return X, np.array(ydxs, dtype=np.float32), np.array(ydys, dtype=np.float32)
    else:
        return X

# ====================================================
# Model Training Helper
# ====================================================
def fit_pair(Xtr, ydx, ydy):
    mx = TabPFNRegressor.create_default_for_version(ModelVersion.V2)
    my = TabPFNRegressor.create_default_for_version(ModelVersion.V2)
    
    mx.ignore_pretraining_limits = True
    my.ignore_pretraining_limits = True
    
    # [수정됨] 속도를 위해 16 -> 1로 변경
    mx.n_estimators = 1 
    my.n_estimators = 1
    
    mx.average_before_softmax = True
    my.average_before_softmax = True
    mx.random_state = SEED
    my.random_state = SEED
    
    mx.fit(Xtr, ydx)
    my.fit(Xtr, ydy)
    return mx, my

# ====================================================
# Data Loading & Preprocessing
# ====================================================
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test_meta = pd.read_csv(f"{DATA_DIR}/test.csv")
sample_sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")

train["game_episode"] = (
    train["game_id"].astype(str)
    + "_" + train["period_id"].astype(str)
    + "_" + train["episode_id"].astype(str)
)
train["is_home_int"] = train["is_home"].astype(int)

test_list = []
for _, row in test_meta.iterrows():
    path = os.path.join(DATA_DIR, row["path"].lstrip("./"))
    df = pd.read_csv(path)
    df["game_id"] = row["game_id"]
    df["game_episode"] = row["game_episode"]
    test_list.append(df)

test = pd.concat(test_list, ignore_index=True)
test["is_home_int"] = test["is_home"].astype(int)

# Basic features
train = add_basic_feats(train)
test = add_basic_feats(test)

# Ordinal Encoding
cat_cols = ["type_name", "result_name", "team_id", "player_id"]
for col in cat_cols:
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    train_vals = train[col].astype(str).values.reshape(-1, 1)
    test_vals  = test[col].astype(str).values.reshape(-1, 1)
    
    oe.fit(train_vals)
    train[col + "_enc"] = oe.transform(train_vals).reshape(-1).astype(int)
    test[col + "_enc"]  = oe.transform(test_vals).reshape(-1).astype(int)

print("Building wide train...")
X_train_full, y_dx, y_dy = build_wide_dataset(train, is_train=True, K=K)
print("Building wide test...")
X_test_full = build_wide_dataset(test, is_train=False, K=K)

print("X_train_full:", X_train_full.shape, "X_test_full:", X_test_full.shape)

# Prepare matrices
train_start_x = X_train_full["start_x_t0"].to_numpy()
train_start_y = X_train_full["start_y_t0"].to_numpy()
test_start_x  = X_test_full["start_x_t0"].to_numpy()
test_start_y  = X_test_full["start_y_t0"].to_numpy()

test_eps = X_test_full["game_episode"].tolist()
train_game = X_train_full["game_id"].to_numpy()

drop_cols = ["game_episode", "start_x_t0", "start_y_t0"]
X_all = X_train_full.drop(columns=drop_cols).fillna(0.0)
X_test = X_test_full.drop(columns=drop_cols).fillna(0.0)

groups = train_game

# ====================================================
# Outer CV Loop (2-Stage Residual Learning)
# ====================================================
outer_gkf = GroupKFold(n_splits=N_OUTER_FOLDS)

best_vals = []
pred_test_x_folds = []
pred_test_y_folds = []

for fold, (tr_idx, va_idx) in enumerate(outer_gkf.split(X_all, groups=groups)):
    print(f"\n===== Outer Fold {fold} =====")
    
    # 1. Data Split
    X_tr = X_all.iloc[tr_idx].copy()
    X_va = X_all.iloc[va_idx].copy()

    ydx_tr = y_dx[tr_idx]
    ydy_tr = y_dy[tr_idx]
    ydx_va = y_dx[va_idx]
    ydy_va = y_dy[va_idx]

    va_sx = train_start_x[va_idx]
    va_sy = train_start_y[va_idx]
    
    X_test_curr = X_test.copy()
    
    # 2. Add Opponent Team ID
    X_tr = add_opponent_team_id(X_tr, team_col="team_id_enc_t0")
    X_va = add_opponent_team_id(X_va, team_col="team_id_enc_t0")
    X_test_curr = add_opponent_team_id(X_test_curr, team_col="team_id_enc_t0")

    # 3. Target Encoding
    # Player ID
    X_tr, X_va, X_test_curr = add_target_encoding(
        X_tr, ydx_tr, ydy_tr, X_va, X_test_curr, col_name="player_id_enc_t0"
    )
    # Team ID
    X_tr, X_va, X_test_curr = add_target_encoding(
        X_tr, ydx_tr, ydy_tr, X_va, X_test_curr, col_name="team_id_enc_t0"
    )
    # Opponent Team ID
    X_tr, X_va, X_test_curr = add_target_encoding(
        X_tr, ydx_tr, ydy_tr, X_va, X_test_curr, col_name="opponent_team_id"
    )

    # 4. Remove game_id before training
    drop_features = ["game_id"]
    X_tr = X_tr.drop(columns=drop_features, errors='ignore')
    X_va = X_va.drop(columns=drop_features, errors='ignore')
    X_test_curr = X_test_curr.drop(columns=drop_features, errors='ignore')

    # 5. Stage 1: Inner CV for OOF
    inner_groups = groups[tr_idx]
    inner_gkf = GroupKFold(n_splits=N_INNER_FOLDS)

    oof_pred1_dx = np.zeros(len(tr_idx), dtype=np.float64)
    oof_pred1_dy = np.zeros(len(tr_idx), dtype=np.float64)

    X_tr_reset = X_tr.reset_index(drop=True)
    ydx_tr_local = ydx_tr
    ydy_tr_local = ydy_tr

    # [수정됨] TQDM으로 진행상황 표시
    print(f"  > Processing Inner Folds (Stage 1)...")
    for inner_fold, (itr, iva) in tqdm(enumerate(inner_gkf.split(X_tr_reset, groups=inner_groups)), 
                                       total=N_INNER_FOLDS, 
                                       desc=f"Outer Fold {fold} Progress"):
        X_itr = X_tr_reset.iloc[itr]
        X_iva = X_tr_reset.iloc[iva]

        mx1, my1 = fit_pair(X_itr, ydx_tr_local[itr], ydy_tr_local[itr])

        oof_pred1_dx[iva] = mx1.predict(X_iva)
        oof_pred1_dy[iva] = my1.predict(X_iva)
        gc.collect()

    # Calculate Residuals
    res_tr_dx = ydx_tr_local - oof_pred1_dx
    res_tr_dy = ydy_tr_local - oof_pred1_dy

    X_tr_stage2 = X_tr_reset.copy()
    X_tr_stage2["pred1_dx"] = oof_pred1_dx
    X_tr_stage2["pred1_dy"] = oof_pred1_dy

    # 6. Fit Final Stage 1 Models
    print("  > Fitting Final Stage 1 Models (Full Train)...")
    mx1_full, my1_full = fit_pair(X_tr, ydx_tr, ydy_tr)

    pred1_va_dx = mx1_full.predict(X_va)
    pred1_va_dy = my1_full.predict(X_va)
    pred1_te_dx = mx1_full.predict(X_test_curr)
    pred1_te_dy = my1_full.predict(X_test_curr)

    # 7. Fit Stage 2 Models (Residuals)
    print("  > Fitting Stage 2 Models (Residuals)...")
    mx2, my2 = fit_pair(X_tr_stage2, res_tr_dx, res_tr_dy)

    X_va_stage2 = X_va.copy()
    X_va_stage2["pred1_dx"] = pred1_va_dx
    X_va_stage2["pred1_dy"] = pred1_va_dy

    X_te_stage2 = X_test_curr.copy()
    X_te_stage2["pred1_dx"] = pred1_te_dx
    X_te_stage2["pred1_dy"] = pred1_te_dy

    pred2_va_dx = mx2.predict(X_va_stage2)
    pred2_va_dy = my2.predict(X_va_stage2)

    pred2_te_dx = mx2.predict(X_te_stage2)
    pred2_te_dy = my2.predict(X_te_stage2)

    # 8. Ensemble Stage 1 + Stage 2
    final_va_dx = pred1_va_dx + pred2_va_dx
    final_va_dy = pred1_va_dy + pred2_va_dy
    final_te_dx = pred1_te_dx + pred2_te_dx
    final_te_dy = pred1_te_dy + pred2_te_dy

    # Restore coordinates & Clip
    va_pred_x = va_sx + final_va_dx
    va_pred_y = va_sy + final_va_dy

    if CLIP_OUTPUT:
        va_pred_x = np.clip(va_pred_x, 0.0, 105.0)
        va_pred_y = np.clip(va_pred_y, 0.0, 68.0)

    va_true_x = va_sx + ydx_va
    va_true_y = va_sy + ydy_va

    val_dist = euclid_np(
        np.stack([va_pred_x, va_pred_y], axis=1),
        np.stack([va_true_x, va_true_y], axis=1),
    )
    best_vals.append(val_dist)
    print(f"Outer Fold {fold}: best val_dist = {val_dist:.5f}")

    te_pred_x = test_start_x + final_te_dx
    te_pred_y = test_start_y + final_te_dy

    if CLIP_OUTPUT:
        te_pred_x = np.clip(te_pred_x, 0.0, 105.0)
        te_pred_y = np.clip(te_pred_y, 0.0, 68.0)

    pred_test_x_folds.append(te_pred_x)
    pred_test_y_folds.append(te_pred_y)

    gc.collect()

# ====================================================
# Summary & Submission
# ====================================================
print("\n========== CV Summary (2-Stage Residual) ==========")
for f, v in enumerate(best_vals):
    print(f"Fold {f}: best val_dist = {v:.5f}")
print(f"Mean val_dist = {np.mean(best_vals):.5f}")
print(f"Std  val_dist = {np.std(best_vals):.5f}")

pred_test_x = np.mean(np.stack(pred_test_x_folds, axis=0), axis=0)
pred_test_y = np.mean(np.stack(pred_test_y_folds, axis=0), axis=0)

if CLIP_OUTPUT:
    pred_test_x = np.clip(pred_test_x, 0.0, 105.0)
    pred_test_y = np.clip(pred_test_y, 0.0, 68.0)

out_df = pd.DataFrame({
    "game_episode": test_eps,
    "end_x": pred_test_x,
    "end_y": pred_test_y,
})

sub = sample_sub.merge(out_df, on="game_episode", how="left")

if "end_x_y" in sub.columns:
    sub["end_x"] = sub["end_x_y"]
    sub["end_y"] = sub["end_y_y"]

sub["end_x"] = sub["end_x"].clip(0.0, 105.0)
sub["end_y"] = sub["end_y"].clip(0.0, 68.0)

sub = sub[["game_episode", "end_x", "end_y"]]
sub.to_csv(SUB_NAME, index=False)
print("Saved:", SUB_NAME)
print(sub.head())