import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RANDOM_STATE = 42
TEST_SIZE = 0.2

TRAIN_PATH = "./train.csv"
TEST_META_PATH = "./test.csv"
SAMPLE_SUB_PATH = "./sample_submission.csv"

OUT_SUB_PATH = "./baseline_laststart_submit.csv"


def euclid(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def compute_valid_score_laststart(train_path=TRAIN_PATH):
    df = pd.read_csv(train_path)
    # episode 내 시간순 정렬
    df = df.sort_values(["game_episode", "time_seconds"]).reset_index(drop=True)

    # episode 단위 split
    episodes = df["game_episode"].unique()
    ep_train, ep_valid = train_test_split(
        episodes, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    valid_df = df[df["game_episode"].isin(ep_valid)]

    # valid episode별 마지막 이벤트 row만 뽑기
    last_rows = valid_df.groupby("game_episode").tail(1)

    # 베이스라인: pred_end = last_start
    pred_x = last_rows["start_x"].to_numpy()
    pred_y = last_rows["start_y"].to_numpy()
    true_x = last_rows["end_x"].to_numpy()
    true_y = last_rows["end_y"].to_numpy()

    dists = euclid(pred_x, pred_y, true_x, true_y)

    print(f"[VALID] episodes: {len(ep_valid)}")
    print(f"[VALID] mean_dist:   {dists.mean():.4f}")
    print(f"[VALID] median_dist: {np.median(dists):.4f}")
    print(f"[VALID] p90_dist:    {np.percentile(dists, 90):.4f}")
    return dists.mean()


def make_test_submission_laststart(
    test_meta_path=TEST_META_PATH,
    sample_sub_path=SAMPLE_SUB_PATH,
    out_path=OUT_SUB_PATH,
):
    test_meta = pd.read_csv(test_meta_path)  # game_episode, path
    sub = pd.read_csv(sample_sub_path)       # game_episode, end_x, end_y(빈칸)
    sub = sub.merge(test_meta, on="game_episode", how="left")

    preds_x, preds_y = [], []

    for _, row in tqdm(sub.iterrows(), total=len(sub)):
        path = row["path"]
        if not isinstance(path, str) or not os.path.exists(path):
            # 혹시 경로가 이상하면 NaN으로 두고 넘어감
            preds_x.append(np.nan)
            preds_y.append(np.nan)
            continue

        g = pd.read_csv(path).sort_values("time_seconds").reset_index(drop=True)

        # 마지막 이벤트의 start가 "정답 직전 좌표"
        last_start_x = float(g.iloc[-1]["start_x"])
        last_start_y = float(g.iloc[-1]["start_y"])

        preds_x.append(last_start_x)
        preds_y.append(last_start_y)

    sub["end_x"] = preds_x
    sub["end_y"] = preds_y

    sub[["game_episode", "end_x", "end_y"]].to_csv(out_path, index=False)
    print(f"[TEST] Saved submission: {out_path}")


if __name__ == "__main__":
    compute_valid_score_laststart()
    make_test_submission_laststart()
