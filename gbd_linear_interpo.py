
#!/usr/bin/env python3
# -*- coding: utf-8 -*-



import os
import math
import random
import time
import warnings
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import wandb

warnings.filterwarnings("ignore", category=UserWarning)


BASE_DIR = "/home/mpagare/Reproject"
PATCH_DIR = os.path.join(BASE_DIR, "ml_patches")
INDEX_CSV = os.path.join(PATCH_DIR, "patch_index.csv")

IMG_SIZE = 256

# Evaluation sampling
NUM_EVAL = 30
EVAL_SEEDS = [11, 22, 33, 44, 55]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_ROOT = os.path.join(BASE_DIR, "gbd_linear_interp_outputs_wandb_paperready")
os.makedirs(OUT_ROOT, exist_ok=True)

# LOYO target years (must have neighbors y-1 and y+1 in the SAME split)
DEFAULT_LOYO_YEARS = [2019, 2020, 2021]

# W&B
WANDB_PROJECT = "gbd_baseline_linear_interp_insar_paperready"
WANDB_ENTITY = None
LOG_WANDB_IMAGES = True
MAX_WANDB_IMAGES_PER_PHASE = 8
LOG_WANDB_IMAGE_TABLE = True

# Cache
EVAL_CACHE = True
MAX_CACHE_ITEMS = 5000

# Pairing keys (patch identity)
PAIR_KEYS = ["row_start", "row_end", "col_start", "col_end"]

# Patch-level split config 
SPLIT_TRAIN_FRAC = 0.80
SPLIT_VAL_FRAC   = 0.10
SPLIT_TEST_FRAC  = 0.10

USE_SPATIAL_BIN_STRATIFICATION = True
SPATIAL_BIN_NX = 8
SPATIAL_BIN_NY = 8

SEED = 42
SPLIT_CSV_OUT = os.path.join(OUT_ROOT, "patch_splits_seed42.csv")


def now_ts() -> str:
    return time.strftime("%a %b %d %I:%M:%S %p %Z %Y", time.localtime())

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _require_cols(df: pd.DataFrame, cols: List[str], name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{name} missing required columns: {missing}")

def normalize_01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    lo = np.percentile(x, 2)
    hi = np.percentile(x, 98)
    if (hi - lo) < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    x = (x - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0).astype(np.float32)

def mse_np(a01: np.ndarray, b01: np.ndarray) -> float:
    d = (a01.astype(np.float32) - b01.astype(np.float32))
    return float(np.mean(d * d))

def mae_np(a01: np.ndarray, b01: np.ndarray) -> float:
    d = (a01.astype(np.float32) - b01.astype(np.float32))
    return float(np.mean(np.abs(d)))

def psnr_from_mse(mse_val: float, data_range: float = 1.0) -> float:
    if mse_val <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse_val))

def fig_to_wandb_image(fig, caption: str = "") -> wandb.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[..., :3].copy()
    return wandb.Image(rgb, caption=caption)

def make_panel_midpoints(A01, P01, B01, title_left, title_mid, title_right):
    fig = plt.figure(figsize=(10, 3.5))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(A01)
    ax1.set_title(title_left)
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(P01)
    ax2.set_title(title_mid)
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(B01)
    ax3.set_title(title_right)
    ax3.axis("off")

    fig.tight_layout()
    return fig

def make_panel_loyo(left01, pred01, gt01, right01, titles):
    fig = plt.figure(figsize=(12, 3.5))
    imgs = [left01, pred01, gt01, right01]
    for i in range(4):
        ax = fig.add_subplot(1, 4, i + 1)
        ax.imshow(imgs[i])
        ax.set_title(titles[i])
        ax.axis("off")
    fig.tight_layout()
    return fig


try:
    import lpips  # noqa
    _HAS_LPIPS = True
except Exception:
    _HAS_LPIPS = False

def _lpips_prepare_3ch_m11(x01: np.ndarray) -> torch.Tensor:
    xm11 = (x01 * 2.0 - 1.0).astype(np.float32)
    t = torch.from_numpy(xm11)[None, None, :, :]
    t = t.repeat(1, 3, 1, 1)
    return t

@torch.no_grad()
def lpips_np(a01: np.ndarray, b01: np.ndarray, lpips_fn) -> float:
    if (lpips_fn is None) or (not _HAS_LPIPS):
        return float("nan")
    ta = _lpips_prepare_3ch_m11(a01).to(DEVICE, non_blocking=True)
    tb = _lpips_prepare_3ch_m11(b01).to(DEVICE, non_blocking=True)
    v = lpips_fn(ta, tb)
    return float(v.detach().float().cpu().item())


def _make_patch_key_df(df_all: pd.DataFrame) -> pd.DataFrame:
    pk = df_all[PAIR_KEYS].drop_duplicates().reset_index(drop=True).copy()
    pk["row_c"] = 0.5 * (pk["row_start"].astype(float) + pk["row_end"].astype(float))
    pk["col_c"] = 0.5 * (pk["col_start"].astype(float) + pk["col_end"].astype(float))
    return pk

def _assign_splits_random(pk: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    n = len(pk)
    order = np.arange(n)
    rng.shuffle(order)

    n_train = int(round(SPLIT_TRAIN_FRAC * n))
    n_val   = int(round(SPLIT_VAL_FRAC * n))
    n_test  = n - n_train - n_val
    if n_test <= 0:
        n_test = max(1, int(round(SPLIT_TEST_FRAC * n)))
        n_train = max(1, n - n_val - n_test)

    split = np.array(["train"] * n, dtype=object)
    split[order[n_train:n_train+n_val]] = "val"
    split[order[n_train+n_val:]] = "test"
    out = pk.copy()
    out["split"] = split
    return out

def _assign_splits_spatial_bins(pk: pd.DataFrame, seed: int, nx: int, ny: int) -> pd.DataFrame:
    out = pk.copy()
    rc = out["row_c"].values
    cc = out["col_c"].values

    r_min, r_max = float(np.min(rc)), float(np.max(rc))
    c_min, c_max = float(np.min(cc)), float(np.max(cc))
    r_span = max(1e-9, r_max - r_min)
    c_span = max(1e-9, c_max - c_min)

    r_bin = np.floor((rc - r_min) / r_span * nx).astype(int)
    c_bin = np.floor((cc - c_min) / c_span * ny).astype(int)
    r_bin = np.clip(r_bin, 0, nx - 1)
    c_bin = np.clip(c_bin, 0, ny - 1)

    out["bin_id"] = r_bin * ny + c_bin

    rng = np.random.RandomState(seed)
    splits = []

    for b in sorted(out["bin_id"].unique().tolist()):
        idx = np.where(out["bin_id"].values == b)[0]
        rng.shuffle(idx)
        nb = len(idx)

        n_train = int(round(SPLIT_TRAIN_FRAC * nb))
        n_val   = int(round(SPLIT_VAL_FRAC * nb))
        n_test  = nb - n_train - n_val
        if n_test <= 0:
            n_test = max(1, int(round(SPLIT_TEST_FRAC * nb)))
            n_train = max(1, nb - n_val - n_test)

        s = np.array(["train"] * nb, dtype=object)
        s_order = np.arange(nb)
        s[s_order[n_train:n_train+n_val]] = "val"
        s[s_order[n_train+n_val:]] = "test"

        for k, gi in enumerate(idx):
            splits.append((gi, s[k]))

    splits = sorted(splits, key=lambda x: x[0])
    out["split"] = [s for _, s in splits]
    return out.drop(columns=["bin_id"])

def add_patch_splits(df_all: pd.DataFrame, seed: int = 42, save_csv: Optional[str] = None) -> pd.DataFrame:
    _require_cols(df_all, [*PAIR_KEYS], "df_all for split assignment")
    pk = _make_patch_key_df(df_all)

    if USE_SPATIAL_BIN_STRATIFICATION:
        pk_s = _assign_splits_spatial_bins(pk, seed=seed, nx=SPATIAL_BIN_NX, ny=SPATIAL_BIN_NY)
    else:
        pk_s = _assign_splits_random(pk, seed=seed)

    df_out = df_all.merge(pk_s[PAIR_KEYS + ["split"]], on=PAIR_KEYS, how="left")
    if df_out["split"].isna().any():
        raise RuntimeError("Split merge produced NaNs. Check PAIR_KEYS consistency.")

    counts = df_out[PAIR_KEYS + ["split"]].drop_duplicates()["split"].value_counts().to_dict()
    print(f"[SPLIT] Unique patch counts: {counts}")

    if save_csv is not None:
        pk_save = df_out[PAIR_KEYS + ["split"]].drop_duplicates().reset_index(drop=True)
        pk_save.to_csv(save_csv, index=False)
        print(f"[SPLIT] Saved patch split mapping: {save_csv}")

    return df_out

def print_split_sanity(df_all: pd.DataFrame):
    u = df_all[PAIR_KEYS + ["split"]].drop_duplicates().copy()
    multi = u.groupby(PAIR_KEYS)["split"].nunique().reset_index()
    bad = multi[multi["split"] != 1]
    if len(bad) > 0:
        raise RuntimeError("Leakage risk: some patch keys appear in multiple splits after assignment.")
    cov = df_all.groupby(["split", "year"]).size().unstack(0, fill_value=0)
    print("\n[SPLIT] Row counts by year x split (informative):")
    print(cov)
    print()


def sample_paired_rows(df: pd.DataFrame, year_a: int, year_b: int, n: int, seed: int = 42) -> pd.DataFrame:
    da = df[df["year"] == int(year_a)].copy()
    db = df[df["year"] == int(year_b)].copy()
    merged = da.merge(db, on=PAIR_KEYS, how="inner", suffixes=("_a", "_b"))
    if len(merged) == 0:
        raise RuntimeError(f"No paired patches found between years {year_a} and {year_b} using keys {PAIR_KEYS}.")
    n = min(int(n), len(merged))
    merged = merged.sample(n=n, replace=False, random_state=seed).reset_index(drop=True)
    out = merged[[*PAIR_KEYS, "patch_id_a", "patch_id_b"]].copy()
    out["year_a"] = int(year_a)
    out["year_b"] = int(year_b)
    return out

def sample_triplet_rows(df: pd.DataFrame, year_left: int, year_mid: int, year_right: int, n: int, seed: int = 42) -> pd.DataFrame:
    dl = df[df["year"] == int(year_left)].copy()
    dm = df[df["year"] == int(year_mid)].copy()
    dr = df[df["year"] == int(year_right)].copy()

    lm = dl.merge(dm, on=PAIR_KEYS, how="inner", suffixes=("_l", "_m"))
    lmr = lm.merge(dr, on=PAIR_KEYS, how="inner", suffixes=("", "_r"))

    if "patch_id_r" not in lmr.columns and "patch_id" in lmr.columns:
        lmr = lmr.rename(columns={"patch_id": "patch_id_r"})
    if "patch_id_l" not in lmr.columns:
        cand = [c for c in lmr.columns if c.endswith("_l") and c.startswith("patch_id")]
        if len(cand) == 1:
            lmr = lmr.rename(columns={cand[0]: "patch_id_l"})
    if "patch_id_m" not in lmr.columns:
        cand = [c for c in lmr.columns if c.endswith("_m") and c.startswith("patch_id")]
        if len(cand) == 1:
            lmr = lmr.rename(columns={cand[0]: "patch_id_m"})

    _require_cols(lmr, ["patch_id_l", "patch_id_m", "patch_id_r"], "Triplet merge result")

    if len(lmr) == 0:
        raise RuntimeError(f"No triplet patches found for years ({year_left},{year_mid},{year_right}) using keys {PAIR_KEYS}.")

    n = min(int(n), len(lmr))
    lmr = lmr.sample(n=n, replace=False, random_state=seed).reset_index(drop=True)

    out = lmr[[*PAIR_KEYS, "patch_id_l", "patch_id_m", "patch_id_r"]].copy()
    out["year_left"] = int(year_left)
    out["year_mid"] = int(year_mid)
    out["year_right"] = int(year_right)
    return out


class PatchCache:
    def __init__(self, enabled: bool = True, max_items: int = 5000):
        self.enabled = enabled
        self.max_items = max_items
        self._d: Dict[str, np.ndarray] = {}

    def get01(self, patch_path: str) -> np.ndarray:
        if not self.enabled:
            raw = np.load(patch_path)
            return normalize_01(raw)
        if patch_path in self._d:
            return self._d[patch_path]
        raw = np.load(patch_path)
        x01 = normalize_01(raw)
        if len(self._d) < self.max_items:
            self._d[patch_path] = x01
        return x01


def eval_single_prediction_metrics(GT01: np.ndarray, P01: np.ndarray):
    ssim_val = float(ssim(GT01, P01, data_range=1.0))
    mse_val = mse_np(GT01, P01)
    mae_val = mae_np(GT01, P01)
    psnr_val = psnr_from_mse(mse_val, data_range=1.0)
    return ssim_val, mse_val, mae_val, psnr_val

def linear_blend(a01: np.ndarray, b01: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    p = (1.0 - alpha) * a01 + alpha * b01
    return np.clip(p.astype(np.float32), 0.0, 1.0)

def _mean_sd(x: List[float]) -> Tuple[float, float]:
    x = np.array(x, dtype=np.float32)
    m = float(np.nanmean(x))
    sd = float(np.nanstd(x, ddof=1)) if np.sum(np.isfinite(x)) >= 2 else 0.0
    return m, sd


def evaluate_consecutive_midpoints_linear_seeded(
    df_all: pd.DataFrame,
    num_eval: int,
    eval_seeds: List[int],
    save_dir: Optional[str] = None,
    wandb_run=None,
    lpips_fn=None,
    tag: str = "val",
):
    print(f"\n=== EVAL 1 ({tag.upper()}): CONSECUTIVE MIDPOINTS (year+0.5) [LINEAR] ===")

    cache = PatchCache(enabled=EVAL_CACHE, max_items=MAX_CACHE_ITEMS)

    years = sorted(df_all["year"].unique().tolist())
    years = [y for y in years if 2018 <= y <= 2025]
    pairs = [(y, y + 1) for y in years if (y + 1) in years]
    print("Year pairs:", pairs)

    all_samples = []
    seed_means = {"ssim": [], "psnr": [], "mse": [], "mae": [], "lpips": []}

    images_logged = 0
    img_table = None
    if LOG_WANDB_IMAGE_TABLE and (wandb_run is not None):
        img_table = wandb.Table(columns=["kind", "pair", "seed", "caption", "panel"])

    for seed in eval_seeds:
        set_seed(seed)
        vals_ssim, vals_psnr, vals_mse, vals_mae, vals_lp = [], [], [], [], []

        for (ya, yb) in pairs:
            mid = ya + 0.5
            paired = sample_paired_rows(df_all, ya, yb, num_eval, seed=seed)

            for _, r in paired.iterrows():
                pa = os.path.join(PATCH_DIR, r["patch_id_a"])
                pb = os.path.join(PATCH_DIR, r["patch_id_b"])

                A01 = cache.get01(pa)
                B01 = cache.get01(pb)
                P01 = linear_blend(A01, B01, alpha=0.5)

                ssim_a, mse_a, mae_a, psnr_a = eval_single_prediction_metrics(A01, P01)
                ssim_b, mse_b, mae_b, psnr_b = eval_single_prediction_metrics(B01, P01)

                ssim_c = 0.5 * (ssim_a + ssim_b)
                psnr_c = 0.5 * (psnr_a + psnr_b)
                mse_c  = 0.5 * (mse_a  + mse_b)
                mae_c  = 0.5 * (mae_a  + mae_b)

                lp_a = lpips_np(A01, P01, lpips_fn)
                lp_b = lpips_np(B01, P01, lpips_fn)
                lp_c = 0.5 * (lp_a + lp_b) if np.isfinite(lp_a) and np.isfinite(lp_b) else float("nan")

                vals_ssim.append(ssim_c)
                vals_psnr.append(psnr_c)
                vals_mse.append(mse_c)
                vals_mae.append(mae_c)
                vals_lp.append(lp_c)

                all_samples.append({
                    "split": tag,
                    "pair": f"{ya}-{yb}",
                    "seed": int(seed),
                    "ssim_combined": float(ssim_c),
                    "psnr_combined": float(psnr_c),
                    "mse_combined": float(mse_c),
                    "mae_combined": float(mae_c),
                    "lpips_combined": float(lp_c) if np.isfinite(lp_c) else np.nan,
                })

                if LOG_WANDB_IMAGES and (wandb_run is not None) and (images_logged < MAX_WANDB_IMAGES_PER_PHASE):
                    fig = make_panel_midpoints(
                        A01, P01, B01,
                        title_left=f"{ya} (endpoint)",
                        title_mid=f"linear {mid}",
                        title_right=f"{yb} (endpoint)"
                    )
                    cap = f"[{tag}] Linear midpoint {ya}->{mid}->{yb} | combined SSIM={ssim_c:.3f}"
                    wi = fig_to_wandb_image(fig, caption=cap)
                    plt.close(fig)

                    if img_table is not None:
                        img_table.add_data("midpoints_linear", f"{ya}-{yb}", int(seed), cap, wi)
                    wandb_run.log({f"{tag}_midpoints_linear/panel_{images_logged}": wi})
                    images_logged += 1

        seed_means["ssim"].append(float(np.mean(vals_ssim)) if len(vals_ssim) else float("nan"))
        seed_means["psnr"].append(float(np.mean(vals_psnr)) if len(vals_psnr) else float("nan"))
        seed_means["mse"].append(float(np.mean(vals_mse))  if len(vals_mse)  else float("nan"))
        seed_means["mae"].append(float(np.mean(vals_mae))  if len(vals_mae)  else float("nan"))
        v = np.array(vals_lp, dtype=np.float32)
        seed_means["lpips"].append(float(np.nanmean(v)) if len(v) else float("nan"))

    mean_ssim, sd_ssim = _mean_sd(seed_means["ssim"])
    mean_psnr, sd_psnr = _mean_sd(seed_means["psnr"])
    mean_mse,  sd_mse  = _mean_sd(seed_means["mse"])
    mean_mae,  sd_mae  = _mean_sd(seed_means["mae"])
    mean_lp,   sd_lp   = _mean_sd(seed_means["lpips"])

    summary = {
        "split": tag,
        "mean_ssim": mean_ssim, "std_ssim": sd_ssim,
        "mean_psnr": mean_psnr, "std_psnr": sd_psnr,
        "mean_mse":  mean_mse,  "std_mse":  sd_mse,
        "mean_mae":  mean_mae,  "std_mae":  sd_mae,
        "mean_lpips": mean_lp,  "std_lpips": sd_lp,
    }

    if save_dir is not None:
        pd.DataFrame(all_samples).to_csv(os.path.join(save_dir, f"{tag}_eval_midpoints_linear_combined_seeded.csv"), index=False)
        pd.DataFrame([summary]).to_csv(os.path.join(save_dir, f"{tag}_summary_midpoints_linear_combined_seeded.csv"), index=False)

    print(f"[{tag.upper()} MIDPOINTS SUMMARY] LINEAR | COMBINED SSIM={mean_ssim:.4f} (std {sd_ssim:.4f}) | COMBINED PSNR={mean_psnr:.2f} (std {sd_psnr:.2f})")

    if (wandb_run is not None) and (img_table is not None):
        wandb_run.log({f"{tag}_midpoints_linear/image_table": img_table})

    return summary


def evaluate_loyo_neighbors_gt_linear_seeded(
    df_all: pd.DataFrame,
    num_eval: int,
    eval_seeds: List[int],
    loyo_years: Optional[List[int]] = None,
    save_dir: Optional[str] = None,
    wandb_run=None,
    lpips_fn=None,
    tag: str = "val",
):
    print(f"\n=== EVAL 2 ({tag.upper()}): LOYO NEIGHBORS (y-1,y+1) WITH REAL GT [LINEAR] ===")

    cache = PatchCache(enabled=EVAL_CACHE, max_items=MAX_CACHE_ITEMS)

    if loyo_years is None:
        loyo_years = DEFAULT_LOYO_YEARS

    print(f"LOYO target years (restricted): {loyo_years}")

    all_samples = []
    seed_means = {"ssim": [], "psnr": [], "mse": [], "mae": [], "lpips": []}

    images_logged = 0
    img_table = None
    if LOG_WANDB_IMAGE_TABLE and (wandb_run is not None):
        img_table = wandb.Table(columns=["kind", "year", "seed", "caption", "panel"])

    for seed in eval_seeds:
        set_seed(seed)
        vals_ssim, vals_psnr, vals_mse, vals_mae, vals_lp = [], [], [], [], []

        for y in loyo_years:
            yl = y - 1
            yr = y + 1
            trip = sample_triplet_rows(df_all, yl, y, yr, num_eval, seed=seed)

            for _, r in trip.iterrows():
                p_left  = os.path.join(PATCH_DIR, r["patch_id_l"])
                p_midGT = os.path.join(PATCH_DIR, r["patch_id_m"])
                p_right = os.path.join(PATCH_DIR, r["patch_id_r"])

                L01 = cache.get01(p_left)
                R01 = cache.get01(p_right)
                GT01 = cache.get01(p_midGT)

                P01 = linear_blend(L01, R01, alpha=0.5)

                ssim_v, mse_v, mae_v, psnr_v = eval_single_prediction_metrics(GT01, P01)
                lp_v = lpips_np(GT01, P01, lpips_fn)

                vals_ssim.append(ssim_v)
                vals_psnr.append(psnr_v)
                vals_mse.append(mse_v)
                vals_mae.append(mae_v)
                vals_lp.append(lp_v)

                all_samples.append({
                    "split": tag,
                    "loyo_year": int(y),
                    "seed": int(seed),
                    "ssim": float(ssim_v),
                    "psnr": float(psnr_v),
                    "mse": float(mse_v),
                    "mae": float(mae_v),
                    "lpips": float(lp_v) if np.isfinite(lp_v) else np.nan,
                })

                if LOG_WANDB_IMAGES and (wandb_run is not None) and (images_logged < MAX_WANDB_IMAGES_PER_PHASE):
                    fig = make_panel_loyo(
                        L01, P01, GT01, R01,
                        titles=[f"{yl} (left)", f"linear pred {y}", f"{y} (GT)", f"{yr} (right)"]
                    )
                    cap = f"[{tag}] Linear LOYO y={y} | SSIM={ssim_v:.3f} PSNR={psnr_v:.2f}"
                    wi = fig_to_wandb_image(fig, caption=cap)
                    plt.close(fig)

                    if img_table is not None:
                        img_table.add_data("loyo_linear", int(y), int(seed), cap, wi)
                    wandb_run.log({f"{tag}_loyo_linear/panel_{images_logged}": wi})
                    images_logged += 1

        seed_means["ssim"].append(float(np.mean(vals_ssim)) if len(vals_ssim) else float("nan"))
        seed_means["psnr"].append(float(np.mean(vals_psnr)) if len(vals_psnr) else float("nan"))
        seed_means["mse"].append(float(np.mean(vals_mse))  if len(vals_mse)  else float("nan"))
        seed_means["mae"].append(float(np.mean(vals_mae))  if len(vals_mae)  else float("nan"))
        v = np.array(vals_lp, dtype=np.float32)
        seed_means["lpips"].append(float(np.nanmean(v)) if len(v) else float("nan"))

    mean_ssim, sd_ssim = _mean_sd(seed_means["ssim"])
    mean_psnr, sd_psnr = _mean_sd(seed_means["psnr"])
    mean_mse,  sd_mse  = _mean_sd(seed_means["mse"])
    mean_mae,  sd_mae  = _mean_sd(seed_means["mae"])
    mean_lp,   sd_lp   = _mean_sd(seed_means["lpips"])

    summary = {
        "split": tag,
        "mean_ssim": mean_ssim, "std_ssim": sd_ssim,
        "mean_psnr": mean_psnr, "std_psnr": sd_psnr,
        "mean_mse":  mean_mse,  "std_mse":  sd_mse,
        "mean_mae":  mean_mae,  "std_mae":  sd_mae,
        "mean_lpips": mean_lp,  "std_lpips": sd_lp,
    }

    if save_dir is not None:
        pd.DataFrame(all_samples).to_csv(os.path.join(save_dir, f"{tag}_eval_loyo_linear_seeded.csv"), index=False)
        pd.DataFrame([summary]).to_csv(os.path.join(save_dir, f"{tag}_summary_loyo_linear_seeded.csv"), index=False)

    print(f"[{tag.upper()} LOYO SUMMARY] LINEAR | Mean SSIM={mean_ssim:.4f} (std {sd_ssim:.4f}) | Mean PSNR={mean_psnr:.2f} (std {sd_psnr:.2f}) | Mean MSE={mean_mse:.6f} (std {sd_mse:.6f}) | Mean MAE={mean_mae:.6f} (std {sd_mae:.6f})")

    if (wandb_run is not None) and (img_table is not None):
        wandb_run.log({f"{tag}_loyo_linear/image_table": img_table})

    return summary


def print_paper_block(mid_row: Dict, loyo_row: Dict, title_prefix: str = ""):
    if title_prefix:
        print(f"\n================ {title_prefix} ================\n")

    print("Midpoint (Consecutive midpoint; combined endpoints = 0.5*(to_A + to_B)) — mean ± SD")
    print("Baseline\tSSIM\tPSNR\tMSE\tMAE\tLPIPS")
    print(
        "Linear\t"
        f"{mid_row['mean_ssim']:.3f} ± {mid_row['std_ssim']:.3f}\t"
        f"{mid_row['mean_psnr']:.3f} ± {mid_row['std_psnr']:.3f}\t"
        f"{mid_row['mean_mse']:.3f} ± {mid_row['std_mse']:.3f}\t"
        f"{mid_row['mean_mae']:.3f} ± {mid_row['std_mae']:.3f}\t"
        f"{mid_row['mean_lpips']:.3f} ± {mid_row['std_lpips']:.3f}"
    )
    print()

    print("LOYO (Leave-one-year-out neighbors with real GT) — mean ± SD")
    print("Baseline\tSSIM\tPSNR\tMSE\tMAE\tLPIPS")
    print(
        "Linear\t"
        f"{loyo_row['mean_ssim']:.3f} ± {loyo_row['std_ssim']:.3f}\t"
        f"{loyo_row['mean_psnr']:.3f} ± {loyo_row['std_psnr']:.3f}\t"
        f"{loyo_row['mean_mse']:.3f} ± {loyo_row['std_mse']:.3f}\t"
        f"{loyo_row['mean_mae']:.3f} ± {loyo_row['std_mae']:.3f}\t"
        f"{loyo_row['mean_lpips']:.3f} ± {loyo_row['std_lpips']:.3f}"
    )


def run_linear_paperready():
    overall_start = time.time()
    set_seed(SEED)

    print(f"DEVICE: {DEVICE}")
    print(f"Index CSV: {INDEX_CSV}")
    print(f"Patches dir: {PATCH_DIR}")
    print(f"Job start: {now_ts()}")
    if DEVICE == "cuda":
        try:
            print("CUDA device:", torch.cuda.get_device_name(0))
        except Exception:
            pass

    df_all = pd.read_csv(INDEX_CSV)
    _require_cols(df_all, ["patch_id", "year", *PAIR_KEYS], "patch_index.csv")
    df_all = df_all[df_all["patch_id"].astype(str).str.endswith(".npy")].copy()
    df_all["year"] = df_all["year"].astype(int)
    df_all = df_all[(df_all["year"] >= 2018) & (df_all["year"] <= 2025)].reset_index(drop=True)
    if len(df_all) == 0:
        raise RuntimeError("df_all empty after filtering years 2018–2025 and .npy patch_id")

    df_all = add_patch_splits(df_all, seed=SEED, save_csv=SPLIT_CSV_OUT)
    print_split_sanity(df_all)

    df_train = df_all[df_all["split"] == "train"].copy()
    df_val   = df_all[df_all["split"] == "val"].copy()
    df_test  = df_all[df_all["split"] == "test"].copy()
    print(f"[SPLIT] Rows: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    save_dir = os.path.join(OUT_ROOT, "linear_interp_paperready_run")
    os.makedirs(save_dir, exist_ok=True)

    wb = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name="linear_interp_paperready",
        config={
            "baseline": "linear_interpolation",
            "protocol": "patch-level train/val/test (no leakage), inspect on val, final report on test",
            "split_csv": SPLIT_CSV_OUT,
            "use_spatial_bin_stratification": USE_SPATIAL_BIN_STRATIFICATION,
            "spatial_bins": [SPATIAL_BIN_NX, SPATIAL_BIN_NY],
            "num_eval": NUM_EVAL,
            "eval_seeds": EVAL_SEEDS,
            "loyo_years": DEFAULT_LOYO_YEARS,
            "metrics": ["SSIM", "PSNR", "MSE", "MAE", "LPIPS"],
            "lpips_enabled": bool(_HAS_LPIPS),
            "note": "No training; midpoint evaluated via endpoint similarity combined score; LOYO uses GT year.",
        },
        reinit="finish_previous",
    )

    lpips_fn = None
    if _HAS_LPIPS:
        try:
            lpips_fn = lpips.LPIPS(net="alex").to(DEVICE).eval()
        except Exception:
            lpips_fn = None

    try:
     
        mid_val = evaluate_consecutive_midpoints_linear_seeded(
            df_all=df_val,
            num_eval=NUM_EVAL,
            eval_seeds=EVAL_SEEDS,
            save_dir=save_dir,
            wandb_run=wb,
            lpips_fn=lpips_fn,
            tag="val",
        )
        loyo_val = evaluate_loyo_neighbors_gt_linear_seeded(
            df_all=df_val,
            num_eval=NUM_EVAL,
            eval_seeds=EVAL_SEEDS,
            loyo_years=DEFAULT_LOYO_YEARS,
            save_dir=save_dir,
            wandb_run=wb,
            lpips_fn=lpips_fn,
            tag="val",
        )
        print_paper_block(mid_val, loyo_val, title_prefix="VALIDATION (inspection only)")

        for k, v in mid_val.items():
            wb.summary[f"val_midpoints_linear/{k}"] = v
        for k, v in loyo_val.items():
            wb.summary[f"val_loyo_linear/{k}"] = v

      
        mid_test = evaluate_consecutive_midpoints_linear_seeded(
            df_all=df_test,
            num_eval=NUM_EVAL,
            eval_seeds=EVAL_SEEDS,
            save_dir=save_dir,
            wandb_run=wb,
            lpips_fn=lpips_fn,
            tag="test",
        )
        loyo_test = evaluate_loyo_neighbors_gt_linear_seeded(
            df_all=df_test,
            num_eval=NUM_EVAL,
            eval_seeds=EVAL_SEEDS,
            loyo_years=DEFAULT_LOYO_YEARS,
            save_dir=save_dir,
            wandb_run=wb,
            lpips_fn=lpips_fn,
            tag="test",
        )
        print_paper_block(mid_test, loyo_test, title_prefix="TEST (final report)")

        for k, v in mid_test.items():
            wb.summary[f"test_midpoints_linear/{k}"] = v
        for k, v in loyo_test.items():
            wb.summary[f"test_loyo_linear/{k}"] = v

        combined = {}
        for k, v in mid_val.items():
            combined[f"val_mid_{k}"] = v
        for k, v in loyo_val.items():
            combined[f"val_loyo_{k}"] = v
        for k, v in mid_test.items():
            combined[f"test_mid_{k}"] = v
        for k, v in loyo_test.items():
            combined[f"test_loyo_{k}"] = v

        pd.DataFrame([combined]).to_csv(os.path.join(save_dir, "SUMMARY_LINEAR_PAPERREADY_VAL_TEST.csv"), index=False)

        print(f"\nSaved outputs under: {save_dir}")
        total_end = time.time()
        print("")
        print(f"Job finished at: {now_ts()}")
        print(f"TOTAL JOB TIME (seconds): {total_end - overall_start:.2f}")
        print("\n")

    finally:
        wb.finish()

if __name__ == "__main__":
    run_linear_paperready()