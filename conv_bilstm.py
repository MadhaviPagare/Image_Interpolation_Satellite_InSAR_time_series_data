

import os
import random
import time
import warnings
from typing import List, Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import wandb

warnings.filterwarnings("ignore", category=UserWarning)


BASE_DIR = "/home/mpagare/Reproject"
PATCH_DIR = os.path.join(BASE_DIR, "ml_patches")
INDEX_CSV = os.path.join(PATCH_DIR, "patch_index.csv")

IMG_SIZE = 256

YEAR_MIN = 2018
YEAR_MAX = 2025

NUM_EVAL = 30

SEED = 42
SEEDS = [11, 22, 33, 44, 55]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_ROOT = os.path.join(BASE_DIR, "gbd_convbilstm_interp_outputs_wandb")
os.makedirs(OUT_ROOT, exist_ok=True)

DEFAULT_LOYO_YEARS = [2019, 2020, 2021]

WANDB_PROJECT = "gbd_baseline_convbilstm_interp_insar"
WANDB_ENTITY = None

LOG_WANDB_IMAGES = True
MAX_WANDB_IMAGES_PER_SEED = 6
LOG_WANDB_IMAGE_TABLE = True

EVAL_CACHE = True
MAX_CACHE_ITEMS = 5000


PAIR_KEYS = ["row_start", "row_end", "col_start", "col_end"]

SPLIT_TRAIN_FRAC = 0.80
SPLIT_VAL_FRAC   = 0.10
SPLIT_TEST_FRAC  = 0.10

USE_SPATIAL_BIN_STRATIFICATION = True
SPATIAL_BIN_NX = 8
SPATIAL_BIN_NY = 8

SPLIT_CSV_OUT = os.path.join(OUT_ROOT, "patch_splits_seed42.csv")


TRAIN_CONVBILSTM = True
NUM_EPOCHS = 50
BATCH_SIZE = 16
NUM_WORKERS = 4
LR = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 8

RETRAIN_ON_TRAIN_PLUS_VAL_FOR_FINAL_TEST = True

MAX_TRAIN_SAMPLES_PER_YEAR = 2000
MAX_VAL_SAMPLES_PER_YEAR = 1000


CONVBILSTM_GRID: List[Dict[str, Any]] = [
    dict(name="cbilstm_e32_h32_d0p10", enc_channels=32, lstm_hidden=32, dropout=0.10),
    dict(name="cbilstm_e32_h64_d0p10", enc_channels=32, lstm_hidden=64, dropout=0.10),
    dict(name="cbilstm_e64_h32_d0p10", enc_channels=64, lstm_hidden=32, dropout=0.10),
    dict(name="cbilstm_e64_h64_d0p10", enc_channels=64, lstm_hidden=64, dropout=0.10),
    dict(name="cbilstm_e64_h64_d0p20", enc_channels=64, lstm_hidden=64, dropout=0.20),
]

TUNE_PRIMARY_METRIC = "ssim"      # maximize
TUNE_TIEBREAKER_METRIC = "lpips"  # minimize

# ===================================================
# Utils
# ===================================================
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


def _fmt_pm(mean_v: float, std_v: float, decimals: int = 3) -> str:
    return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"

def make_pm_table_from_across(
    across: Dict[str, float],
    prefix: str,
    col_name: str = "Interpolation",
    metrics: Optional[List[str]] = None,
    decimals_map: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    if metrics is None:
        metrics = ["MAE", "PSNR", "SSIM", "MSE", "LPIPS"]
    if decimals_map is None:
        decimals_map = {"MAE": 3, "PSNR": 3, "SSIM": 3, "MSE": 3, "LPIPS": 3}

    rows = []
    for metric in metrics:
        key_mean = f"{prefix}/mean_{metric.lower()}"
        key_std = f"{prefix}/std_{metric.lower()}"
        if (key_mean not in across) or (key_std not in across):
            raise KeyError(f"Missing keys for {metric}: {key_mean} / {key_std}")
        rows.append({
            "Metric": metric,
            col_name: _fmt_pm(
                float(across[key_mean]),
                float(across[key_std]),
                decimals=int(decimals_map.get(metric, 3)),
            ),
        })
    return pd.DataFrame(rows)

def print_pm_table(df_pm: pd.DataFrame, title: str = "", col_name: str = "Interpolation") -> None:
    if title:
        print("\n" + title)
    w = int(df_pm["Metric"].astype(str).str.len().max())
    print(f"{'Metric'.ljust(w)}  {col_name}")
    for _, r in df_pm.iterrows():
        print(f"{str(r['Metric']).ljust(w)}  {str(r[col_name])}")


class LPIPSMetric:
    """
    LPIPS expects images in [-1,1], 3-channel, shape [N,3,H,W].
    We replicate 1-channel InSAR to 3 channels.
    """
    def __init__(self, device: str = "cpu", net: str = "alex"):
        try:
            import lpips  # noqa
        except Exception as e:
            raise RuntimeError(
                "LPIPS not available. Install it with:\n"
                "  pip install lpips\n"
                "Then re-run."
            ) from e
        import lpips  # type: ignore
        self.device = device
        self.model = lpips.LPIPS(net=net).to(device)
        self.model.eval()

    @staticmethod
    def _to_lpips_tensor(x01: np.ndarray, device: str) -> torch.Tensor:
        x = torch.from_numpy(x01).float()[None, None, :, :]
        x = x.repeat(1, 3, 1, 1)
        x = x * 2.0 - 1.0
        return x.to(device)

    @torch.no_grad()
    def __call__(self, a01: np.ndarray, b01: np.ndarray) -> float:
        ta = self._to_lpips_tensor(a01, self.device)
        tb = self._to_lpips_tensor(b01, self.device)
        v = self.model(ta, tb)
        return float(v.squeeze().detach().cpu().item())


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
    split[order[n_train:n_train + n_val]] = "val"
    split[order[n_train + n_val:]] = "test"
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
        s[s_order[n_train:n_train + n_val]] = "val"
        s[s_order[n_train + n_val:]] = "test"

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


def sample_paired_rows(df: pd.DataFrame, year_a: int, year_b: int, n: int, seed: int) -> pd.DataFrame:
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

def sample_triplet_rows(df: pd.DataFrame, year_left: int, year_mid: int, year_right: int, n: int, seed: int) -> pd.DataFrame:
    dl = df[df["year"] == int(year_left)].copy()
    dm = df[df["year"] == int(year_mid)].copy()
    dr = df[df["year"] == int(year_right)].copy()

    lm = dl.merge(dm, on=PAIR_KEYS, how="inner", suffixes=("_l", "_m"))
    lmr = lm.merge(dr, on=PAIR_KEYS, how="inner", suffixes=("", "_r"))

    if len(lmr) == 0:
        raise RuntimeError(f"No triplet patches found for years ({year_left},{year_mid},{year_right}) using keys {PAIR_KEYS}.")

    if "patch_id_r" not in lmr.columns and "patch_id" in lmr.columns:
        lmr = lmr.rename(columns={"patch_id": "patch_id_r"})

    required = {"patch_id_l", "patch_id_m", "patch_id_r"}
    missing = required - set(lmr.columns)
    if missing:
        raise RuntimeError(
            f"Triplet merge missing columns {missing}. "
            f"Available columns: {list(lmr.columns)}"
        )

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

def eval_metrics_all(GT01: np.ndarray, P01: np.ndarray, lpips_fn: LPIPSMetric) -> Dict[str, float]:
    ssim_val = float(ssim(GT01, P01, data_range=1.0))
    mse_val = mse_np(GT01, P01)
    mae_val = mae_np(GT01, P01)
    psnr_val = psnr_from_mse(mse_val, data_range=1.0)
    lpips_val = float(lpips_fn(GT01, P01))
    return {"ssim": ssim_val, "mse": mse_val, "mae": mae_val, "psnr": psnr_val, "lpips": lpips_val}


class ConvEncoder(nn.Module):
    def __init__(self, enc_channels: int = 64, dropout: float = 0.1):
        super().__init__()
        c1 = max(16, enc_channels // 2)
        c2 = enc_channels

        self.net = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 256 -> 128

            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128 -> 64

            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(2),  # 64 -> 32
        )

    def forward(self, x):
        return self.net(x)  # [N, C, 32, 32] for 256 input

class ConvBiLSTMInterpolator(nn.Module):
    """
    Image-to-image Conv-BiLSTM interpolator.

    For each endpoint image:
      1) encode with CNN -> feature map [N, C, H', W']
      2) for each spatial location, form a time sequence of length 2 using [left,right]
      3) apply BiLSTM over time dimension
      4) aggregate temporal output to a fused latent map
      5) decode fused latent map to interpolated image
    """
    def __init__(self, enc_channels: int = 64, lstm_hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.enc_channels = enc_channels
        self.lstm_hidden = lstm_hidden
        self.dropout_p = dropout

        self.encoder = ConvEncoder(enc_channels=enc_channels, dropout=dropout)

        self.bilstm = nn.LSTM(
            input_size=enc_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )

        fused_c = 2 * lstm_hidden

        self.decoder = nn.Sequential(
            nn.Conv2d(fused_c, fused_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(fused_c),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(fused_c, enc_channels, kernel_size=2, stride=2),  # 32 -> 64
            nn.BatchNorm2d(enc_channels),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(enc_channels, enc_channels // 2, kernel_size=2, stride=2),  # 64 -> 128
            nn.BatchNorm2d(enc_channels // 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(enc_channels // 2, enc_channels // 4, kernel_size=2, stride=2),  # 128 -> 256
            nn.BatchNorm2d(enc_channels // 4),
            nn.ReLU(inplace=True),

            nn.Conv2d(enc_channels // 4, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # left/right: [N,1,256,256]
        fL = self.encoder(left)   # [N,C,Hb,Wb]
        fR = self.encoder(right)  # [N,C,Hb,Wb]

        N, C, Hb, Wb = fL.shape

        seq = torch.stack([fL, fR], dim=1)              # [N,2,C,Hb,Wb]
        seq = seq.permute(0, 3, 4, 1, 2).contiguous()   # [N,Hb,Wb,2,C]
        seq = seq.view(N * Hb * Wb, 2, C)               # [N*Hb*Wb,2,C]

        out, _ = self.bilstm(seq)                       # [N*Hb*Wb,2,2H]
        fused = out.mean(dim=1)                         # [N*Hb*Wb,2H]
        fused = fused.view(N, Hb, Wb, 2 * self.lstm_hidden).permute(0, 3, 1, 2).contiguous()
        pred = self.decoder(fused)                      # [N,1,256,256]
        return pred.clamp(0.0, 1.0)

def build_convbilstm_model_from_cfg(cfg: Dict[str, Any], device: str = DEVICE) -> ConvBiLSTMInterpolator:
    m = ConvBiLSTMInterpolator(
        enc_channels=int(cfg["enc_channels"]),
        lstm_hidden=int(cfg["lstm_hidden"]),
        dropout=float(cfg["dropout"]),
    ).to(device)
    return m

@torch.no_grad()
def convbilstm_interpolate_01(model: ConvBiLSTMInterpolator, a01: np.ndarray, b01: np.ndarray, device: str = DEVICE) -> np.ndarray:
    ta = torch.from_numpy(a01).float()[None, None, :, :].to(device)
    tb = torch.from_numpy(b01).float()[None, None, :, :].to(device)
    pred = model(ta, tb)
    p01 = pred[0, 0].detach().cpu().numpy().astype(np.float32)
    return np.clip(p01, 0.0, 1.0).astype(np.float32)


class LOYOTripletDataset(Dataset):
    def __init__(self, rows_df: pd.DataFrame, patch_dir: str, cache: Optional[PatchCache] = None):
        self.rows_df = rows_df.reset_index(drop=True)
        self.patch_dir = patch_dir
        self.cache = cache

    def __len__(self):
        return len(self.rows_df)

    def _load01(self, patch_id: str) -> np.ndarray:
        path = os.path.join(self.patch_dir, patch_id)
        if self.cache is None:
            return normalize_01(np.load(path))
        return self.cache.get01(path)

    def __getitem__(self, idx):
        r = self.rows_df.iloc[idx]
        left = self._load01(r["patch_id_l"])
        mid  = self._load01(r["patch_id_m"])
        right = self._load01(r["patch_id_r"])

        left = torch.from_numpy(left).float().unsqueeze(0)
        mid = torch.from_numpy(mid).float().unsqueeze(0)
        right = torch.from_numpy(right).float().unsqueeze(0)
        return left, right, mid

def _available_years(df: pd.DataFrame) -> List[int]:
    ys = sorted(df["year"].unique().tolist())
    return [y for y in ys if YEAR_MIN <= y <= YEAR_MAX]

def _consecutive_pairs_in_split(df: pd.DataFrame) -> List[Tuple[int, int]]:
    years = _available_years(df)
    return [(y, y + 1) for y in years if (y + 1) in years]

def _loyo_years_in_split(df: pd.DataFrame, loyo_years: List[int]) -> List[int]:
    years = set(_available_years(df))
    ok = []
    for y in loyo_years:
        if (y in years) and ((y - 1) in years) and ((y + 1) in years):
            ok.append(y)
    return ok

def build_loyo_triplets_df(
    df_split: pd.DataFrame,
    loyo_years: List[int],
    seed: int,
    max_samples_per_year: Optional[int],
) -> pd.DataFrame:
    rows = []
    ok_years = _loyo_years_in_split(df_split, loyo_years)
    for y in ok_years:
        yl = y - 1
        yr = y + 1
        try:
            n_big = 10**9 if max_samples_per_year is None else int(max_samples_per_year)
            trip = sample_triplet_rows(df_split, yl, y, yr, n=n_big, seed=seed + y)
            trip["loyo_year"] = y
            rows.append(trip)
        except Exception as e:
            print(f"[DATA] [WARN] Skipping LOYO year {y}: {e}")
            continue

    if len(rows) == 0:
        return pd.DataFrame(columns=[*PAIR_KEYS, "patch_id_l", "patch_id_m", "patch_id_r", "year_left", "year_mid", "year_right", "loyo_year"])
    out = pd.concat(rows, axis=0, ignore_index=True)
    return out


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    running_loss = 0.0
    n = 0

    for left, right, target in loader:
        left = left.to(device, non_blocking=True)
        right = right.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        pred = model(left, right)

        loss_l1 = F.l1_loss(pred, target)
        loss_mse = F.mse_loss(pred, target)
        loss = 0.7 * loss_l1 + 0.3 * loss_mse

        loss.backward()
        optimizer.step()

        bs = left.size(0)
        running_loss += float(loss.item()) * bs
        n += bs

    return running_loss / max(1, n)

@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()
    running_loss = 0.0
    n = 0

    for left, right, target in loader:
        left = left.to(device, non_blocking=True)
        right = right.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        pred = model(left, right)

        loss_l1 = F.l1_loss(pred, target)
        loss_mse = F.mse_loss(pred, target)
        loss = 0.7 * loss_l1 + 0.3 * loss_mse

        bs = left.size(0)
        running_loss += float(loss.item()) * bs
        n += bs

    return running_loss / max(1, n)

def fit_convbilstm_model(
    model: ConvBiLSTMInterpolator,
    train_triplets_df: pd.DataFrame,
    val_triplets_df: pd.DataFrame,
    save_ckpt_path: str,
    seed: int,
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    num_workers: int = NUM_WORKERS,
    device: str = DEVICE,
    wandb_run=None,
    log_prefix: str = "",
) -> ConvBiLSTMInterpolator:
    if len(train_triplets_df) == 0:
        raise RuntimeError("Training triplets are empty. Cannot train Conv-BiLSTM.")
    if len(val_triplets_df) == 0:
        raise RuntimeError("Validation triplets are empty. Cannot train Conv-BiLSTM.")

    train_cache = PatchCache(enabled=EVAL_CACHE, max_items=MAX_CACHE_ITEMS)
    val_cache = PatchCache(enabled=EVAL_CACHE, max_items=MAX_CACHE_ITEMS)

    train_ds = LOYOTripletDataset(train_triplets_df, PATCH_DIR, cache=train_cache)
    val_ds = LOYOTripletDataset(val_triplets_df, PATCH_DIR, cache=val_cache)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_epoch = -1
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, device)
        va_loss = validate_one_epoch(model, val_loader, device)

        if wandb_run is not None:
            wandb_run.log({
                f"{log_prefix}/epoch": epoch,
                f"{log_prefix}/train_loss": tr_loss,
                f"{log_prefix}/val_loss": va_loss,
            })

        print(f"[TRAIN] {log_prefix} epoch={epoch:03d} train_loss={tr_loss:.6f} val_loss={va_loss:.6f}")

        if va_loss < best_val:
            best_val = va_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                },
                save_ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f"[TRAIN] Early stopping at epoch={epoch}, best_epoch={best_epoch}, best_val={best_val:.6f}")
            break

    ckpt = torch.load(save_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def evaluate_consecutive_midpoints_convbilstm(
    model: ConvBiLSTMInterpolator,
    df_split: pd.DataFrame,
    seed: int,
    num_eval: int,
    save_dir: str,
    lpips_fn: LPIPSMetric,
    tag: str,
    cfg_name: str,
    wandb_run=None,
) -> pd.DataFrame:
    print(f"\n=== EVAL 1 (Conv-BiLSTM:{cfg_name}) [{tag.upper()}]: CONSECUTIVE MIDPOINTS (year+0.5) ===")

    cache = PatchCache(enabled=EVAL_CACHE, max_items=MAX_CACHE_ITEMS)
    pairs = _consecutive_pairs_in_split(df_split)
    print(f"[{tag}] Year pairs:", pairs)

    all_rows = []
    images_logged = 0

    img_table = None
    if LOG_WANDB_IMAGE_TABLE and (wandb_run is not None):
        img_table = wandb.Table(columns=["split", "kind", "pair", "seed", "cfg", "caption", "panel"])

    for (ya, yb) in pairs:
        try:
            paired = sample_paired_rows(df_split, ya, yb, num_eval, seed=seed)
        except Exception as e:
            print(f"[{tag}] [WARN] Skipping pair {ya}-{yb}: {e}")
            continue

        for _, r in paired.iterrows():
            pa = os.path.join(PATCH_DIR, r["patch_id_a"])
            pb = os.path.join(PATCH_DIR, r["patch_id_b"])

            A01 = cache.get01(pa)
            B01 = cache.get01(pb)
            P01 = convbilstm_interpolate_01(model, A01, B01, device=DEVICE)

            mA = eval_metrics_all(A01, P01, lpips_fn)
            mB = eval_metrics_all(B01, P01, lpips_fn)

            all_rows.append({
                "split": tag,
                "pair": f"{ya}-{yb}",
                "seed": int(seed),
                "cfg": cfg_name,
                "ssim_to_A": mA["ssim"], "psnr_to_A": mA["psnr"], "mse_to_A": mA["mse"], "mae_to_A": mA["mae"], "lpips_to_A": mA["lpips"],
                "ssim_to_B": mB["ssim"], "psnr_to_B": mB["psnr"], "mse_to_B": mB["mse"], "mae_to_B": mB["mae"], "lpips_to_B": mB["lpips"],
            })

            if LOG_WANDB_IMAGES and (wandb_run is not None) and (images_logged < MAX_WANDB_IMAGES_PER_SEED):
                fig = make_panel_midpoints(
                    A01, P01, B01,
                    title_left=f"{ya} (endpoint)",
                    title_mid=f"Conv-BiLSTM mid ({ya}+0.5)",
                    title_right=f"{yb} (endpoint)"
                )
                cap = (
                    f"[{tag}] cfg={cfg_name} midpoint {ya}->{ya+0.5}->{yb} | "
                    f"SSIM(P,A)={mA['ssim']:.3f}, LPIPS(P,A)={mA['lpips']:.3f} | "
                    f"SSIM(P,B)={mB['ssim']:.3f}, LPIPS(P,B)={mB['lpips']:.3f}"
                )
                wi = fig_to_wandb_image(fig, caption=cap)
                plt.close(fig)

                wandb_run.log({f"{tag}_midpoints_convbilstm/{cfg_name}/seed_{seed}/panel_{images_logged}": wi})
                if img_table is not None:
                    img_table.add_data(tag, "midpoints_convbilstm", f"{ya}-{yb}", int(seed), cfg_name, cap, wi)
                images_logged += 1

    out = pd.DataFrame(all_rows)
    out_path = os.path.join(save_dir, f"{tag}_eval_midpoints_convbilstm_{cfg_name}_seed_{seed}.csv")
    out.to_csv(out_path, index=False)
    print(f"[{tag.upper()} MIDPOINTS Conv-BiLSTM:{cfg_name}] Saved: {out_path}")

    if (wandb_run is not None) and (img_table is not None):
        wandb_run.log({f"{tag}_midpoints_convbilstm/{cfg_name}/image_table_seed_{seed}": img_table})

    return out


def evaluate_loyo_neighbors_gt_convbilstm(
    model: ConvBiLSTMInterpolator,
    df_split: pd.DataFrame,
    seed: int,
    num_eval: int,
    loyo_years: List[int],
    save_dir: str,
    lpips_fn: LPIPSMetric,
    tag: str,
    cfg_name: str,
    wandb_run=None,
) -> pd.DataFrame:
    print(f"\n=== EVAL 2 (Conv-BiLSTM:{cfg_name}) [{tag.upper()}]: LOYO NEIGHBORS (y-1,y+1) WITH REAL GT ===")

    cache = PatchCache(enabled=EVAL_CACHE, max_items=MAX_CACHE_ITEMS)
    ok_years = _loyo_years_in_split(df_split, loyo_years)
    print(f"[{tag}] LOYO target years (available in this split): {ok_years}")

    rows = []
    images_logged = 0

    img_table = None
    if LOG_WANDB_IMAGE_TABLE and (wandb_run is not None):
        img_table = wandb.Table(columns=["split", "kind", "year", "seed", "cfg", "caption", "panel"])

    for y in ok_years:
        yl = y - 1
        yr = y + 1

        try:
            trip = sample_triplet_rows(df_split, yl, y, yr, num_eval, seed=seed)
        except Exception as e:
            print(f"[{tag}] [WARN] Skipping LOYO year {y}: {e}")
            continue

        for _, r in trip.iterrows():
            p_left  = os.path.join(PATCH_DIR, r["patch_id_l"])
            p_midGT = os.path.join(PATCH_DIR, r["patch_id_m"])
            p_right = os.path.join(PATCH_DIR, r["patch_id_r"])

            L01 = cache.get01(p_left)
            R01 = cache.get01(p_right)
            GT01 = cache.get01(p_midGT)

            P01 = convbilstm_interpolate_01(model, L01, R01, device=DEVICE)
            m = eval_metrics_all(GT01, P01, lpips_fn)

            rows.append({
                "split": tag,
                "loyo_year": int(y),
                "seed": int(seed),
                "cfg": cfg_name,
                "ssim": m["ssim"],
                "psnr": m["psnr"],
                "mse": m["mse"],
                "mae": m["mae"],
                "lpips": m["lpips"],
            })

            if LOG_WANDB_IMAGES and (wandb_run is not None) and (images_logged < MAX_WANDB_IMAGES_PER_SEED):
                fig = make_panel_loyo(
                    L01, P01, GT01, R01,
                    titles=[f"{yl} (left)", f"Conv-BiLSTM pred {y}", f"{y} (GT)", f"{yr} (right)"]
                )
                cap = f"[{tag}] cfg={cfg_name} LOYO y={y} | SSIM={m['ssim']:.3f} PSNR={m['psnr']:.2f} LPIPS={m['lpips']:.3f}"
                wi = fig_to_wandb_image(fig, caption=cap)
                plt.close(fig)

                wandb_run.log({f"{tag}_loyo_convbilstm/{cfg_name}/seed_{seed}/panel_{images_logged}": wi})
                if img_table is not None:
                    img_table.add_data(tag, "loyo_convbilstm", int(y), int(seed), cfg_name, cap, wi)
                images_logged += 1

    out = pd.DataFrame(rows)
    out_path = os.path.join(save_dir, f"{tag}_eval_loyo_convbilstm_{cfg_name}_seed_{seed}.csv")
    out.to_csv(out_path, index=False)
    print(f"[{tag.upper()} LOYO Conv-BiLSTM:{cfg_name}] Saved: {out_path}")

    if (wandb_run is not None) and (img_table is not None):
        wandb_run.log({f"{tag}_loyo_convbilstm/{cfg_name}/image_table_seed_{seed}": img_table})

    return out


def summarize_across_seeds(per_seed_summary: List[Dict[str, float]], prefix: str) -> Dict[str, float]:
    df = pd.DataFrame(per_seed_summary)
    out = {}
    for k in df.columns:
        if k == "seed":
            continue
        out[f"{prefix}/mean_{k}"] = float(df[k].mean())
        out[f"{prefix}/std_{k}"] = float(df[k].std(ddof=1)) if len(df) > 1 else 0.0
    return out

def _print_across_seed_block(across: Dict[str, float], prefix: str, metrics_order: List[str]) -> None:
    print("\nAcross-seed stability (mean ± std of seed-means):")
    for m in metrics_order:
        mk = m.lower()
        mean_k = f"{prefix}/mean_{mk}"
        std_k = f"{prefix}/std_{mk}"
        if mean_k in across and std_k in across:
            print(f"  {mk}: {across[mean_k]:.6f} ± {across[std_k]:.6f}")

def train_cfg_seed_model(
    cfg: Dict[str, Any],
    seed: int,
    df_train_fit: pd.DataFrame,
    df_val_fit: pd.DataFrame,
    save_dir: str,
    wandb_run=None,
) -> str:
    cfg_name = str(cfg["name"])
    ckpt_path = os.path.join(save_dir, f"convbilstm_{cfg_name}_seed_{seed}.pth")

    if os.path.exists(ckpt_path):
        print(f"[TRAIN] Reusing existing checkpoint: {ckpt_path}")
        return ckpt_path

    set_seed(seed)
    model = build_convbilstm_model_from_cfg(cfg, device=DEVICE)

    train_triplets = build_loyo_triplets_df(
        df_train_fit,
        loyo_years=DEFAULT_LOYO_YEARS,
        seed=seed,
        max_samples_per_year=MAX_TRAIN_SAMPLES_PER_YEAR,
    )
    val_triplets = build_loyo_triplets_df(
        df_val_fit,
        loyo_years=DEFAULT_LOYO_YEARS,
        seed=seed,
        max_samples_per_year=MAX_VAL_SAMPLES_PER_YEAR,
    )

    if len(train_triplets) == 0:
        raise RuntimeError(f"No training LOYO triplets found for cfg={cfg_name}, seed={seed}.")
    if len(val_triplets) == 0:
        raise RuntimeError(f"No validation LOYO triplets found for cfg={cfg_name}, seed={seed}.")

    print(f"[TRAIN] cfg={cfg_name} seed={seed} train_triplets={len(train_triplets)} val_triplets={len(val_triplets)}")
    fit_convbilstm_model(
        model=model,
        train_triplets_df=train_triplets,
        val_triplets_df=val_triplets,
        save_ckpt_path=ckpt_path,
        seed=seed,
        epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        num_workers=NUM_WORKERS,
        device=DEVICE,
        wandb_run=wandb_run,
        log_prefix=f"train_convbilstm/{cfg_name}/seed_{seed}",
    )

    return ckpt_path

def load_trained_model(cfg: Dict[str, Any], ckpt_path: str, device: str = DEVICE) -> ConvBiLSTMInterpolator:
    model = build_convbilstm_model_from_cfg(cfg, device=device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def tune_convbilstm_on_val_loyo(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    lpips_fn: LPIPSMetric,
    save_dir: str,
    wandb_run=None,
) -> Dict[str, Any]:
    """
    Returns best config dict from CONVBILSTM_GRID, chosen ONLY using VAL LOYO.
    """
    print("\n===================================")
    print("TUNING Conv-BiLSTM on VAL LOYO (GT)")
    print("===================================")

    tuning_rows = []

    for cfg in CONVBILSTM_GRID:
        cfg_name = str(cfg["name"])
        print(f"\n--- TUNE CANDIDATE: {cfg_name} ---")

        per_seed = []
        for seed in SEEDS:
            set_seed(seed)

            ckpt_path = train_cfg_seed_model(
                cfg=cfg,
                seed=seed,
                df_train_fit=df_train,
                df_val_fit=df_val,
                save_dir=save_dir,
                wandb_run=wandb_run,
            )

            model = load_trained_model(cfg, ckpt_path, device=DEVICE)

            out_loyo = evaluate_loyo_neighbors_gt_convbilstm(
                model=model,
                df_split=df_val,
                seed=seed,
                num_eval=NUM_EVAL,
                loyo_years=DEFAULT_LOYO_YEARS,
                save_dir=save_dir,
                lpips_fn=lpips_fn,
                tag="val",
                cfg_name=cfg_name,
                wandb_run=wandb_run,
            )

            s = {
                "seed": int(seed),
                "ssim": float(out_loyo["ssim"].mean()) if len(out_loyo) else float("nan"),
                "psnr": float(out_loyo["psnr"].mean()) if len(out_loyo) else float("nan"),
                "mse": float(out_loyo["mse"].mean()) if len(out_loyo) else float("nan"),
                "mae": float(out_loyo["mae"].mean()) if len(out_loyo) else float("nan"),
                "lpips": float(out_loyo["lpips"].mean()) if len(out_loyo) else float("nan"),
            }
            per_seed.append(s)

        per_seed_df = pd.DataFrame(per_seed)
        per_seed_path = os.path.join(save_dir, f"TUNE_VAL_LOYO_{cfg_name}_per_seed.csv")
        per_seed_df.to_csv(per_seed_path, index=False)

        across = summarize_across_seeds(per_seed, prefix=f"val_loyo_convbilstm/{cfg_name}")
        if wandb_run is not None:
            wandb_run.log(across)

        mean_ssim = float(across.get(f"val_loyo_convbilstm/{cfg_name}/mean_ssim", np.nan))
        mean_lpips = float(across.get(f"val_loyo_convbilstm/{cfg_name}/mean_lpips", np.nan))

        tuning_rows.append({
            "cfg": cfg_name,
            **{k: cfg[k] for k in cfg if k != "name"},
            "val_loyo_mean_ssim": mean_ssim,
            "val_loyo_mean_lpips": mean_lpips,
            "val_loyo_std_ssim": float(across.get(f"val_loyo_convbilstm/{cfg_name}/std_ssim", np.nan)),
            "val_loyo_std_lpips": float(across.get(f"val_loyo_convbilstm/{cfg_name}/std_lpips", np.nan)),
        })

        print(f"[TUNE:{cfg_name}] VAL LOYO mean SSIM={mean_ssim:.6f} | mean LPIPS={mean_lpips:.6f}")

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_csv = os.path.join(save_dir, "TUNING_TABLE_VAL_LOYO_CONVBILSTM.csv")
    tuning_df.to_csv(tuning_csv, index=False)
    print(f"\nSaved tuning table: {tuning_csv}")

    tuning_df2 = tuning_df.copy()
    tuning_df2 = tuning_df2.replace([np.inf, -np.inf], np.nan).dropna(subset=["val_loyo_mean_ssim", "val_loyo_mean_lpips"])
    if len(tuning_df2) == 0:
        raise RuntimeError("Tuning failed: all configs produced NaNs on VAL LOYO. Check splits or LOYO years availability.")

    tuning_df2 = tuning_df2.sort_values(
        by=["val_loyo_mean_ssim", "val_loyo_mean_lpips"],
        ascending=[False, True]
    ).reset_index(drop=True)

    best_cfg_name = str(tuning_df2.loc[0, "cfg"])
    best_cfg = None
    for cfg in CONVBILSTM_GRID:
        if str(cfg["name"]) == best_cfg_name:
            best_cfg = cfg
            break
    if best_cfg is None:
        raise RuntimeError(f"Internal error: could not resolve best cfg '{best_cfg_name}' from grid.")

    print("\n===================================")
    print(f"BEST CONFIG (from VAL LOYO): {best_cfg_name}")
    print(best_cfg)
    print("===================================\n")

    if wandb_run is not None:
        wandb_run.summary["best_cfg_name"] = best_cfg_name
        for k, v in best_cfg.items():
            wandb_run.summary[f"best_cfg/{k}"] = v
        wandb_run.log({"tuning/val_loyo_table": wandb.Table(dataframe=tuning_df)})

    with open(os.path.join(save_dir, "BEST_CFG_VAL_LOYO_CONVBILSTM.txt"), "w") as f:
        f.write(f"BEST_CFG_NAME: {best_cfg_name}\n")
        for k, v in best_cfg.items():
            f.write(f"{k}: {v}\n")

    return best_cfg


def run_convbilstm_protocol():
    set_seed(SEED)

    print(f"DEVICE: {DEVICE}")
    print(f"Index CSV: {INDEX_CSV}")
    print(f"Patches dir: {PATCH_DIR}")
    print(f"Job start: {now_ts()}")

    df_all = pd.read_csv(INDEX_CSV)
    _require_cols(df_all, ["patch_id", "year", *PAIR_KEYS], "patch_index.csv")

    df_all = df_all[df_all["patch_id"].astype(str).str.endswith(".npy")].copy()
    df_all["year"] = df_all["year"].astype(int)
    df_all = df_all[(df_all["year"] >= YEAR_MIN) & (df_all["year"] <= YEAR_MAX)].copy()
    if len(df_all) == 0:
        raise RuntimeError(f"df_all empty after filtering years {YEAR_MIN}–{YEAR_MAX} and .npy patch_id")

    df_all = add_patch_splits(df_all, seed=SEED, save_csv=SPLIT_CSV_OUT)
    print_split_sanity(df_all)

    df_train = df_all[df_all["split"] == "train"].copy()
    df_val   = df_all[df_all["split"] == "val"].copy()
    df_test  = df_all[df_all["split"] == "test"].copy()
    print(f"[SPLIT] Rows: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    save_dir = os.path.join(OUT_ROOT, "convbilstm_protocol_run")
    os.makedirs(save_dir, exist_ok=True)

    lpips_fn = LPIPSMetric(device=DEVICE, net="alex")

    wb = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name="convbilstm_protocol_patch_split_val_tune_then_test",
        config={
            "baseline": "Conv-BiLSTM (Convolutional Bidirectional LSTM)",
            "num_eval": NUM_EVAL,
            "seeds": SEEDS,
            "loyo_years_requested": DEFAULT_LOYO_YEARS,
            "metrics": ["SSIM", "PSNR", "MSE", "MAE", "LPIPS"],
            "years": f"{YEAR_MIN}-{YEAR_MAX}",
            "split_protocol": "patch-level train/val/test (no leakage). Tune on VAL LOYO, report TEST once with chosen cfg.",
            "split_fracs": {"train": SPLIT_TRAIN_FRAC, "val": SPLIT_VAL_FRAC, "test": SPLIT_TEST_FRAC},
            "use_spatial_bin_stratification": USE_SPATIAL_BIN_STRATIFICATION,
            "spatial_bins": [SPATIAL_BIN_NX, SPATIAL_BIN_NY],
            "split_csv": SPLIT_CSV_OUT,
            "train_convbilstm": TRAIN_CONVBILSTM,
            "retrain_train_plus_val_for_final_test": RETRAIN_ON_TRAIN_PLUS_VAL_FOR_FINAL_TEST,
            "tuning_grid_size": len(CONVBILSTM_GRID),
            "tune_primary_metric": TUNE_PRIMARY_METRIC,
            "tune_tiebreaker_metric": TUNE_TIEBREAKER_METRIC,
            "num_epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
        },
        reinit="finish_previous",
    )

    try:
       
        best_cfg = tune_convbilstm_on_val_loyo(
            df_train=df_train,
            df_val=df_val,
            lpips_fn=lpips_fn,
            save_dir=save_dir,
            wandb_run=wb,
        )
        best_cfg_name = str(best_cfg["name"])

        
        print("\n==============================")
        print(f"FINAL TRAINING using BEST cfg from VAL: {best_cfg_name}")
        print("==============================")

        final_models = {}
        for seed in SEEDS:
            set_seed(seed)

            if RETRAIN_ON_TRAIN_PLUS_VAL_FOR_FINAL_TEST:
                df_train_final = pd.concat([df_train, df_val], axis=0, ignore_index=True)
                df_val_final = df_val.copy()
            else:
                df_train_final = df_train.copy()
                df_val_final = df_val.copy()

            ckpt_path = os.path.join(save_dir, f"FINAL_convbilstm_{best_cfg_name}_seed_{seed}.pth")
            if not os.path.exists(ckpt_path):
                train_triplets = build_loyo_triplets_df(
                    df_train_final,
                    loyo_years=DEFAULT_LOYO_YEARS,
                    seed=seed,
                    max_samples_per_year=MAX_TRAIN_SAMPLES_PER_YEAR,
                )
                val_triplets = build_loyo_triplets_df(
                    df_val_final,
                    loyo_years=DEFAULT_LOYO_YEARS,
                    seed=seed,
                    max_samples_per_year=MAX_VAL_SAMPLES_PER_YEAR,
                )
                if len(train_triplets) == 0:
                    raise RuntimeError(f"No final training triplets found for seed={seed}.")
                if len(val_triplets) == 0:
                    raise RuntimeError(f"No final validation triplets found for seed={seed}.")

                model = build_convbilstm_model_from_cfg(best_cfg, device=DEVICE)
                fit_convbilstm_model(
                    model=model,
                    train_triplets_df=train_triplets,
                    val_triplets_df=val_triplets,
                    save_ckpt_path=ckpt_path,
                    seed=seed,
                    epochs=NUM_EPOCHS,
                    batch_size=BATCH_SIZE,
                    lr=LR,
                    weight_decay=WEIGHT_DECAY,
                    num_workers=NUM_WORKERS,
                    device=DEVICE,
                    wandb_run=wb,
                    log_prefix=f"final_train_convbilstm/{best_cfg_name}/seed_{seed}",
                )

            final_models[seed] = load_trained_model(best_cfg, ckpt_path, device=DEVICE)

        
        print("\n==============================")
        print(f"FINAL TEST EVAL using BEST cfg from VAL: {best_cfg_name}")
        print("==============================")

        # TEST MIDPOINTS
        midpoint_seed_summaries = []
        for seed in SEEDS:
            set_seed(seed)
            best_model = final_models[seed]

            out_mid = evaluate_consecutive_midpoints_convbilstm(
                model=best_model,
                df_split=df_test,
                seed=seed,
                num_eval=NUM_EVAL,
                save_dir=save_dir,
                lpips_fn=lpips_fn,
                tag="test",
                cfg_name=best_cfg_name,
                wandb_run=wb,
            )

            s = {
                "seed": int(seed),
                "ssim_to_A": float(out_mid["ssim_to_A"].mean()) if len(out_mid) else float("nan"),
                "psnr_to_A": float(out_mid["psnr_to_A"].mean()) if len(out_mid) else float("nan"),
                "mse_to_A": float(out_mid["mse_to_A"].mean()) if len(out_mid) else float("nan"),
                "mae_to_A": float(out_mid["mae_to_A"].mean()) if len(out_mid) else float("nan"),
                "lpips_to_A": float(out_mid["lpips_to_A"].mean()) if len(out_mid) else float("nan"),
                "ssim_to_B": float(out_mid["ssim_to_B"].mean()) if len(out_mid) else float("nan"),
                "psnr_to_B": float(out_mid["psnr_to_B"].mean()) if len(out_mid) else float("nan"),
                "mse_to_B": float(out_mid["mse_to_B"].mean()) if len(out_mid) else float("nan"),
                "mae_to_B": float(out_mid["mae_to_B"].mean()) if len(out_mid) else float("nan"),
                "lpips_to_B": float(out_mid["lpips_to_B"].mean()) if len(out_mid) else float("nan"),
            }
            s["ssim"]  = 0.5 * (s["ssim_to_A"] + s["ssim_to_B"])
            s["psnr"]  = 0.5 * (s["psnr_to_A"] + s["psnr_to_B"])
            s["mse"]   = 0.5 * (s["mse_to_A"]  + s["mse_to_B"])
            s["mae"]   = 0.5 * (s["mae_to_A"]  + s["mae_to_B"])
            s["lpips"] = 0.5 * (s["lpips_to_A"] + s["lpips_to_B"])
            midpoint_seed_summaries.append(s)

            wb.log({
                f"test_midpoints_convbilstm_best/seed": seed,
                **{f"test_midpoints_convbilstm_best/{k}": v for k, v in s.items() if k != "seed"}
            })

        mid_seed_df = pd.DataFrame(midpoint_seed_summaries)
        mid_seed_df.to_csv(os.path.join(save_dir, f"TEST_summary_midpoints_CONVBILSTM_BEST_{best_cfg_name}_per_seed.csv"), index=False)

        mid_across = summarize_across_seeds(midpoint_seed_summaries, prefix=f"test_midpoints_convbilstm_best_across_seeds/{best_cfg_name}")
        wb.log(mid_across)

        print(f"\n[TEST MIDPOINTS Conv-BiLSTM BEST={best_cfg_name}] COMBINED endpoints (0.5*(to_A + to_B)) across-seed stability:")
        _print_across_seed_block(mid_across, f"test_midpoints_convbilstm_best_across_seeds/{best_cfg_name}", ["SSIM", "PSNR", "MSE", "MAE", "LPIPS"])

        midpoint_comb_table = make_pm_table_from_across(
            across=mid_across,
            prefix=f"test_midpoints_convbilstm_best_across_seeds/{best_cfg_name}",
            col_name="Interpolation",
            metrics=["MAE", "PSNR", "SSIM", "MSE", "LPIPS"],
            decimals_map={"MAE": 3, "PSNR": 3, "SSIM": 3, "MSE": 3, "LPIPS": 3},
        )
        print_pm_table(midpoint_comb_table, title=f"[TEST MIDPOINTS Conv-BiLSTM BEST={best_cfg_name}] Table (COMBINED endpoints, mean ± std across seeds)", col_name="Interpolation")
        midpoint_comb_table.to_csv(os.path.join(save_dir, f"TABLE_TEST_MIDPOINTS_CONVBILSTM_BEST_{best_cfg_name}_COMBINED_mean_pm_std.csv"), index=False)
        with open(os.path.join(save_dir, f"TABLE_TEST_MIDPOINTS_CONVBILSTM_BEST_{best_cfg_name}_COMBINED_mean_pm_std.tex"), "w") as f:
            f.write(midpoint_comb_table.to_latex(index=False, escape=False))

        # TEST LOYO
        loyo_seed_summaries = []
        for seed in SEEDS:
            set_seed(seed)
            best_model = final_models[seed]

            out_loyo = evaluate_loyo_neighbors_gt_convbilstm(
                model=best_model,
                df_split=df_test,
                seed=seed,
                num_eval=NUM_EVAL,
                loyo_years=DEFAULT_LOYO_YEARS,
                save_dir=save_dir,
                lpips_fn=lpips_fn,
                tag="test",
                cfg_name=best_cfg_name,
                wandb_run=wb,
            )

            s = {
                "seed": int(seed),
                "ssim": float(out_loyo["ssim"].mean()) if len(out_loyo) else float("nan"),
                "psnr": float(out_loyo["psnr"].mean()) if len(out_loyo) else float("nan"),
                "mse": float(out_loyo["mse"].mean()) if len(out_loyo) else float("nan"),
                "mae": float(out_loyo["mae"].mean()) if len(out_loyo) else float("nan"),
                "lpips": float(out_loyo["lpips"].mean()) if len(out_loyo) else float("nan"),
            }
            loyo_seed_summaries.append(s)

            wb.log({
                f"test_loyo_convbilstm_best/seed": seed,
                **{f"test_loyo_convbilstm_best/{k}": v for k, v in s.items() if k != "seed"}
            })

        loyo_seed_df = pd.DataFrame(loyo_seed_summaries)
        loyo_seed_df.to_csv(os.path.join(save_dir, f"TEST_summary_loyo_CONVBILSTM_BEST_{best_cfg_name}_per_seed.csv"), index=False)

        loyo_across = summarize_across_seeds(loyo_seed_summaries, prefix=f"test_loyo_convbilstm_best_across_seeds/{best_cfg_name}")
        wb.log(loyo_across)

        print(f"\n[TEST LOYO Conv-BiLSTM BEST={best_cfg_name}] Across-seed stability (mean ± std of seed-means):")
        _print_across_seed_block(loyo_across, f"test_loyo_convbilstm_best_across_seeds/{best_cfg_name}", ["SSIM", "PSNR", "MSE", "MAE", "LPIPS"])

        loyo_table = make_pm_table_from_across(
            across=loyo_across,
            prefix=f"test_loyo_convbilstm_best_across_seeds/{best_cfg_name}",
            col_name="Interpolation",
            metrics=["MAE", "PSNR", "SSIM", "MSE", "LPIPS"],
            decimals_map={"MAE": 3, "PSNR": 3, "SSIM": 3, "MSE": 3, "LPIPS": 3},
        )
        print_pm_table(loyo_table, title=f"[TEST LOYO Conv-BiLSTM BEST={best_cfg_name}] Table (mean ± std across seeds)", col_name="Interpolation")
        loyo_table.to_csv(os.path.join(save_dir, f"TABLE_TEST_LOYO_CONVBILSTM_BEST_{best_cfg_name}_mean_pm_std.csv"), index=False)
        with open(os.path.join(save_dir, f"TABLE_TEST_LOYO_CONVBILSTM_BEST_{best_cfg_name}_mean_pm_std.tex"), "w") as f:
            f.write(loyo_table.to_latex(index=False, escape=False))

       
        
        combined = {
            "best_cfg_name": best_cfg_name,
            "split_csv": SPLIT_CSV_OUT,
            "use_spatial_bin_stratification": USE_SPATIAL_BIN_STRATIFICATION,
            "spatial_bins": f"{SPATIAL_BIN_NX}x{SPATIAL_BIN_NY}",
            "seeds": ",".join(map(str, SEEDS)),
            "loyo_years_requested": ",".join(map(str, DEFAULT_LOYO_YEARS)),
            "years": f"{YEAR_MIN}-{YEAR_MAX}",
        }
        for k, v in best_cfg.items():
            combined[f"best_cfg/{k}"] = v

        summary_dict = dict(wb.summary._as_dict())

        for prefix in [
            f"test_midpoints_convbilstm_best_across_seeds/{best_cfg_name}",
            f"test_loyo_convbilstm_best_across_seeds/{best_cfg_name}",
        ]:
            for metric in ["ssim", "psnr", "mse", "mae", "lpips"]:
                mk = f"{prefix}/mean_{metric}"
                sk = f"{prefix}/std_{metric}"
                if (mk in summary_dict) and (sk in summary_dict):
                    combined[mk] = float(summary_dict[mk])
                    combined[sk] = float(summary_dict[sk])

        pd.DataFrame([combined]).to_csv(
            os.path.join(save_dir, "SUMMARY_CONVBILSTM_TUNEVAL_THEN_TEST_BESTCFG.csv"),
            index=False
        )

        for k, v in combined.items():
            wb.summary[k] = v

        print(f"\nSaved outputs under: {save_dir}")
        print("Done.")

    finally:
        wb.finish()

if __name__ == "__main__":
    run_convbilstm_protocol()