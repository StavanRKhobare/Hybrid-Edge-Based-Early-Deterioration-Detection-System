# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DGAT-CrossAttn SEPSIS — CELL 1                                             ║
# ║  Option 1  — 100% positive patients + soft-capped negatives (~4:1 ratio)   ║
# ║  Option 2  — SEQ_LEN = 24h                                                  ║
# ║  Option 3  — LOOKAHEAD = 3h                                                  ║
# ║  Option 8  — Feature engineering (ShockIndex, SOFA proxy, etc.)             ║
# ║  Option 9  — Data-driven correlation adjacency (built per fold in Cell 2)   ║
# ║  Option 10 — Sinusoidal positional encoding (applied in Cell 2 model)       ║
# ║  Option 11 — Focal Loss gamma = 2.0                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
import os, json, math, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              roc_curve, precision_recall_curve,
                              precision_score, recall_score, f1_score)
import matplotlib.pyplot as plt
from tqdm import tqdm
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
DATA_DIRS = [
    '/teamspace/studios/this_studio/training_setA/training',
    '/teamspace/studios/this_studio/training_setB/training_setB',
]
SAVE_DIR        = '/teamspace/lightning_storage/model2'
SEQ_LEN         = 24        # Option 2: 24h history window
LOOKAHEAD       = 3         # Option 3: predict 3h ahead
SUBSET_FRACTION = 1.00      # all positive patients kept; negatives are soft-capped below
NEG_POS_RATIO   = None      # None = keep all negatives (recommended for best generalization)
N_FOLDS         = 5
HIDDEN_DIM      = 128
DROPOUT         = 0.3
BATCH_SIZE      = 128
NUM_EPOCHS      = 50
LR_DGAT         = 3e-5
WEIGHT_DECAY    = 1e-4
GRAD_CLIP       = 1.0
FOCAL_GAMMA     = 2.0       # Option 11
EARLY_STOP_PAT  = 12
SEED            = 42
CORR_THRESHOLD  = 0.30      # Option 9

# Imbalance strategy knobs
# - NEG_POS_RATIO caps negative PATIENTS (data-level).
# - USE_WEIGHTED_SAMPLER balances WINDOW batches (training-level).
# Use ONE aggressively; using both often hurts calibration.
USE_WEIGHTED_SAMPLER = True

# Positive-only augmentation (train only)
AUGMENT_POSITIVES = True
AUG_NOISE_STD     = 0.03
AUG_TIME_MASK_P   = 0.10
AUG_FEAT_DROP_P   = 0.05

# EMA improves validation stability/PR curves without changing architecture
USE_EMA = True
EMA_DECAY = 0.999
# ═══════════════════════════════════════════════════════════════════════════════

def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Config] device={device}  seq_len={SEQ_LEN}h  lookahead={LOOKAHEAD}h  "
      f"neg:pos cap={NEG_POS_RATIO}:1  epochs={NUM_EPOCHS}  "
      f"batch={BATCH_SIZE}  lr={LR_DGAT}  gamma={FOCAL_GAMMA}")

# ── FEATURES ──────────────────────────────────────────────────────────────────
VITAL_SIGNS  = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp','EtCO2']
LAB_TESTS    = ['BaseExcess','HCO3','FiO2','pH','PaCO2','SaO2','AST','BUN',
                'Alkalinephos','Calcium','Chloride','Creatinine','Bilirubin_direct',
                'Glucose','Lactate','Magnesium','Phosphate','Potassium',
                'Bilirubin_total','TroponinI','Hct','Hgb','PTT','WBC',
                'Fibrinogen','Platelets']
DEMOGRAPHICS = ['Age','Gender','Unit1','Unit2','HospAdmTime','ICULOS']
ENGINEERED   = ['ShockIndex','O2Efficiency','HRVariability','LactateTrend','SOFAProxy']

ALL_FEATURES = VITAL_SIGNS + LAB_TESTS + DEMOGRAPHICS + ENGINEERED   # 45 total
TARGET       = 'SepsisLabel'
N_FEATURES   = len(ALL_FEATURES)

print(f"[Features] {N_FEATURES} total  "
      f"({len(VITAL_SIGNS)} vital + {len(LAB_TESTS)} lab + "
      f"{len(DEMOGRAPHICS)} demo + {len(ENGINEERED)} engineered)")


# ── DATASET ───────────────────────────────────────────────────────────────────
class ClinicalDataset(Dataset):
    def __init__(self, X, y, augment=False, seed=SEED):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(int(seed))
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = self.X[i]
        y = self.y[i]

        if self.augment and float(y.item()) >= 0.5:
            # On-the-fly augmentation for positive windows only.
            # Works well for EHR time series and avoids doubling memory.
            if AUG_NOISE_STD and AUG_NOISE_STD > 0:
                x = x + torch.randn_like(x) * float(AUG_NOISE_STD)

            # Time masking: drop random timesteps across all features
            if AUG_TIME_MASK_P and AUG_TIME_MASK_P > 0:
                t = x.shape[0]
                mask = torch.rand(t, device=x.device) < float(AUG_TIME_MASK_P)
                if mask.any():
                    x = x.clone()
                    x[mask] = 0.0

            # Feature dropout: drop random feature channels across all timesteps
            if AUG_FEAT_DROP_P and AUG_FEAT_DROP_P > 0:
                d = x.shape[1]
                fmask = torch.rand(d, device=x.device) < float(AUG_FEAT_DROP_P)
                if fmask.any():
                    x = x.clone()
                    x[:, fmask] = 0.0

        return x, y.unsqueeze(0)


# ── IMPUTATION ────────────────────────────────────────────────────────────────
def _impute(df):
    df = df.copy()
    for col in VITAL_SIGNS:
        if col in df.columns:
            df[col] = df[col].ffill().fillna(df[col].mean())
    for col in LAB_TESTS:
        if col in df.columns:
            df[col] = df[col].ffill().bfill().fillna(df[col].median())
    for col in DEMOGRAPHICS:
        if col not in df.columns: continue
        df[col] = df[col].fillna(df[col].median() if col == 'Age' else 0)
    return df


# ── FEATURE ENGINEERING (Option 8) ───────────────────────────────────────────
def engineer_features(df):
    """
    5 clinically-informed derived features:
      ShockIndex    — HR / SBP:         elevated in circulatory failure
      O2Efficiency  — O2Sat / Resp:     drops in respiratory compromise
      HRVariability — rolling std(HR):  reduced HRV precedes sepsis
      LactateTrend  — diff(Lactate):    rising = worsening tissue perfusion
      SOFAProxy     — 4-part score:     simplified multi-organ dysfunction
    """
    df = df.copy()
    sbp_s  = df['SBP'].replace(0, np.nan).fillna(120.0)
    resp_s = df['Resp'].replace(0, np.nan).fillna(16.0)

    df['ShockIndex']    = df['HR'] / sbp_s
    df['O2Efficiency']  = df['O2Sat'] / resp_s
    df['HRVariability'] = df['HR'].rolling(3, min_periods=1).std().fillna(0.0)
    df['LactateTrend']  = df['Lactate'].diff().fillna(0.0)
    df['SOFAProxy']     = (
        (df['Creatinine'].fillna(1.0)      > 1.2).astype(float) +
        (df['Platelets'].fillna(200.0)     < 150).astype(float) +
        (df['Bilirubin_total'].fillna(0.5) > 1.2).astype(float) +
        (df['MAP'].fillna(75.0)            < 70 ).astype(float)
    )
    for col in ENGINEERED:
        df[col] = df[col].fillna(0.0)
    return df


# ── WINDOWING ─────────────────────────────────────────────────────────────────
def _make_windows(df, seq_len, lookahead):
    for col in ALL_FEATURES:
        if col not in df.columns:
            df[col] = 0.0
    if TARGET not in df.columns:
        df[TARGET] = 0
    features = df[ALL_FEATURES].values.astype(np.float32)
    labels   = df[TARGET].values.astype(np.float32)
    T = len(features)
    if T < seq_len + lookahead:
        return None, None
    wins, labs = [], []
    for i in range(T - seq_len - lookahead + 1):
        wins.append(features[i : i + seq_len])
        labs.append(labels[i + seq_len - 1 + lookahead])
    return np.array(wins, dtype=np.float32), np.array(labs, dtype=np.float32)


# ── PATIENT LOADING ───────────────────────────────────────────────────────────
def load_patients(data_dirs, seq_len=SEQ_LEN, lookahead=LOOKAHEAD):
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    pw, pl, pids, phe = [], [], [], []
    for data_dir in data_dirs:
        if not os.path.isdir(data_dir):
            print(f"  [skip] {data_dir} not found")
            continue
        files = sorted([f for f in os.listdir(data_dir) if f.endswith('.psv')])
        print(f"  Loading {len(files)} files from {os.path.basename(data_dir)}…")
        for i, fname in enumerate(files):
            if i % 4000 == 0:
                print(f"    {i}/{len(files)}", flush=True)
            df = pd.read_csv(os.path.join(data_dir, fname), sep='|')
            if df.empty: continue
            has_event = int(df[TARGET].max()) if TARGET in df.columns else 0
            df = _impute(df)
            df = engineer_features(df)
            X, y = _make_windows(df, seq_len, lookahead)
            if X is None: continue
            pw.append(X); pl.append(y)
            pids.append(f"{os.path.basename(data_dir)}/{fname}")
            phe.append(has_event)
    print(f"  Total loaded: {len(pids)} patients")
    return pw, pl, pids, phe


# ── SOFT NEGATIVE CAPPING (replaces aggressive discard) ───────────────────────
def cap_negatives(pw, pl, pids, phe, neg_pos_ratio=NEG_POS_RATIO, seed=SEED):
    """
    Keep ALL positive patients.
    Randomly keep at most (neg_pos_ratio × n_positive) negative patients.
    This reduces the ratio from ~13:1 → ~4:1 without losing any positive data.

    Combined SetA + SetB stats:
      Positive patients : 2,932  (SetA 1,790 + SetB 1,142)
      Negative patients : 37,404 (SetA 18,546 + SetB 18,858)
      Raw ratio         : ~12.8:1
      After cap (4:1)   : keep 11,728 negatives → ratio 4:1
    """
    if neg_pos_ratio is None:
        print("  [NegCap] Disabled (NEG_POS_RATIO=None) — keeping all negative patients")
        return pw, pl, pids, phe

    rng     = np.random.default_rng(seed)
    pos_idx = [i for i, e in enumerate(phe) if e == 1]
    neg_idx = [i for i, e in enumerate(phe) if e == 0]

    max_neg = len(pos_idx) * neg_pos_ratio
    if len(neg_idx) > max_neg:
        kept_neg = rng.choice(neg_idx, size=max_neg, replace=False).tolist()
        print(f"  [NegCap] Positives kept : {len(pos_idx)}")
        print(f"  [NegCap] Negatives kept : {len(kept_neg)}  "
              f"(capped from {len(neg_idx)} → {neg_pos_ratio}:1 ratio)")
        print(f"  [NegCap] Discarded      : {len(neg_idx) - len(kept_neg)} negative patients")
    else:
        kept_neg = neg_idx
        print(f"  [NegCap] Ratio already ≤ {neg_pos_ratio}:1 — no capping needed.")

    final_idx = sorted(pos_idx + kept_neg)
    rng.shuffle(final_idx)

    pw_f   = [pw[i]   for i in final_idx]
    pl_f   = [pl[i]   for i in final_idx]
    pids_f = [pids[i] for i in final_idx]
    phe_f  = [phe[i]  for i in final_idx]

    total = len(phe_f)
    n_pos = sum(phe_f)
    print(f"  [NegCap] Final dataset  : {total} patients  "
          f"({n_pos} pos / {total-n_pos} neg)  ratio={( total-n_pos)/n_pos:.1f}:1")
    return pw_f, pl_f, pids_f, phe_f


# ── DATA-DRIVEN CORRELATION ADJACENCY (Option 9) ──────────────────────────────
def build_correlation_adj(X_train, threshold=CORR_THRESHOLD):
    """
    Feature-feature adjacency from Pearson correlations on training data.
    X_train : (N, T, D) → (N*T, D) → |corr| > threshold → binary adj (D, D)
    """
    X_flat = X_train.reshape(-1, X_train.shape[-1])
    stds   = X_flat.std(axis=0)
    valid  = stds > 1e-8
    D      = X_train.shape[-1]
    adj    = np.eye(D, dtype=np.float32)
    if valid.sum() > 1:
        sub = np.corrcoef(X_flat[:, valid].T)
        idx = np.where(valid)[0]
        for ii, i in enumerate(idx):
            for jj, j in enumerate(idx):
                adj[i, j] = sub[ii, jj]
    adj = (np.abs(adj) > threshold).astype(np.float32)
    np.fill_diagonal(adj, 0)
    density = adj.sum() / (D * (D - 1))
    print(f"  [CorrGraph] D={D}  edge_density={density:.1%}  threshold={threshold}")
    return torch.tensor(adj)


# ── PATIENT-LEVEL CV SPLITS ───────────────────────────────────────────────────
def patient_level_cv_splits(phe, n_folds=N_FOLDS, seed=SEED):
    rng    = np.random.default_rng(seed)
    arr    = np.arange(len(phe))
    e_idx  = arr[[i for i in range(len(phe)) if phe[i] == 1]]
    ne_idx = arr[[i for i in range(len(phe)) if phe[i] == 0]]
    rng.shuffle(e_idx); rng.shuffle(ne_idx)
    e_folds  = np.array_split(e_idx,  n_folds)
    ne_folds = np.array_split(ne_idx, n_folds)
    splits = []
    for k in range(n_folds):
        val   = np.concatenate([e_folds[k], ne_folds[k]])
        train = np.concatenate([np.concatenate(e_folds[:k]  + e_folds[k+1:]),
                                np.concatenate(ne_folds[:k] + ne_folds[k+1:])])
        splits.append((train.tolist(), val.tolist()))
    return splits


def assemble_fold(pw, pl, indices):
    return (np.concatenate([pw[i] for i in indices]),
            np.concatenate([pl[i] for i in indices]))


def fit_normalize(X_train):
    scaler = StandardScaler()
    shape  = X_train.shape
    X_flat = np.nan_to_num(X_train.reshape(-1, shape[-1]), nan=0.0)
    scaler.fit(X_flat)
    return scaler, scaler.transform(X_flat).reshape(shape)


def apply_normalize(scaler, X):
    shape = X.shape
    return scaler.transform(
        np.nan_to_num(X.reshape(-1, shape[-1]), nan=0.0)
    ).reshape(shape)


def compute_pos_weight(y):
    pos = y.sum(); neg = len(y) - pos
    return neg / max(pos, 1)


# ── WEIGHTED DATA LOADER (Option 1) ───────────────────────────────────────────
def make_loaders(X_tr, y_tr, X_vl, y_vl, batch_size=BATCH_SIZE):
    """
    Optional WeightedRandomSampler: balanced batches.
    NOTE: If you already use NEG_POS_RATIO capping, forcing ~50/50 windows can hurt calibration.
    num_workers=0 on CPU (avoids multiprocessing errors), 2 on GPU.
    """
    nw = 0 if device.type == 'cpu' else 2
    pm = device.type == 'cuda'
    tr_ds = ClinicalDataset(X_tr, y_tr, augment=AUGMENT_POSITIVES)
    vl_ds = ClinicalDataset(X_vl, y_vl)
    if USE_WEIGHTED_SAMPLER:
        cc = np.bincount(y_tr.astype(int))
        w  = np.where(y_tr == 1, 1.0 / cc[1], 1.0 / cc[0])
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.DoubleTensor(w), len(w), replacement=True)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler,
                               num_workers=nw, pin_memory=pm)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                               num_workers=nw, pin_memory=pm)
    vl_loader = DataLoader(vl_ds, batch_size=batch_size * 2, shuffle=False,
                           num_workers=nw, pin_memory=pm)
    return tr_loader, vl_loader


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def apply_to(self, model):
        self.backup = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name].data)

    def restore(self, model):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.backup[name].data)
        self.backup = {}


# ── MAIN DATA PREP ────────────────────────────────────────────────────────────
def prepare_dataset(data_dirs=DATA_DIRS, seq_len=SEQ_LEN, lookahead=LOOKAHEAD,
                    n_folds=N_FOLDS, seed=SEED):
    print(f"\n[DataPrep] Loading from {len(data_dirs)} dataset(s)")
    print(f"           seq_len={seq_len}h  lookahead={lookahead}h  folds={n_folds}")

    pw, pl, pids, phe = load_patients(data_dirs, seq_len, lookahead)

    tw = sum(len(x) for x in pw)
    tp = sum(y.sum() for y in pl)
    print(f"\n  Raw: {len(pids)} patients | {tw:,} windows | "
          f"{int(tp):,} positive ({tp/tw*100:.1f}%)")
    print(f"  Patient-level: {sum(phe)} positive / {len(phe)-sum(phe)} negative patients")

    # Soft cap negatives to NEG_POS_RATIO:1
    pw, pl, pids, phe = cap_negatives(pw, pl, pids, phe, NEG_POS_RATIO, seed)

    tw2 = sum(len(x) for x in pw)
    tp2 = sum(y.sum() for y in pl)
    print(f"\n  After cap: {len(pids)} patients | {tw2:,} windows | "
          f"{int(tp2):,} positive ({tp2/tw2*100:.1f}%)")

    if NEG_POS_RATIO is None:
        print("   Negative patient cap: disabled (keeping all negatives)")
    else:
        # This is only an approximate estimate (actual kept negatives depends on per-set and any later filtering).
        print(f"   After {NEG_POS_RATIO}:1 cap  keeping ~{sum(phe) * NEG_POS_RATIO:,.0f} negatives")

    cv_splits = patient_level_cv_splits(phe, n_folds, seed)
    return pw, pl, pids, phe, cv_splits
# NOTE: Run Cell 1 first. All CONFIG variables come from Cell 1.
# HIDDEN_DIM reduced to 64 (was 128) → ~116K params, prevents overfitting
HIDDEN_DIM = 64   # override Cell 1 value for this model

# ── LOSS (Option 11) ──────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Binary focal loss built on BCEWithLogitsLoss with pos_weight.
    This avoids coupling "alpha" to class ratios (which can be unstable when sampling).
    """
    def __init__(self, pos_weight=1.0, gamma=2.0):
        super().__init__()
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight)))
        self.gamma = gamma

    def forward(self, logits, targets):
        logits  = logits.view(-1)
        targets = targets.view(-1)
        bce     = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight.to(logits.device),
            reduction='none'
        )
        p_t     = torch.exp(-bce)
        return ((1 - p_t) ** self.gamma * bce).mean()


def make_focal_loss(pos_weight, gamma=FOCAL_GAMMA):
    print(f"  FocalLoss  gamma={gamma}  pos_weight={pos_weight:.1f}")
    return FocalLoss(pos_weight=pos_weight, gamma=gamma)


# ── SINUSOIDAL POSITIONAL ENCODING (Option 10) ────────────────────────────────
class SinusoidalPE(nn.Module):
    """
    Standard Transformer-style sinusoidal positional encoding.
    Injects absolute time-step position into the hidden sequence.
    Input / Output : (B, T, D)  — shape preserved
    """
    def __init__(self, d_model, max_len=256, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        self.register_buffer('pe', pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return self.drop(x + self.pe[:, :x.size(1)])


# ── GRAPH ATTENTION LAYER ─────────────────────────────────────────────────────
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_f, out_f, dropout=0.2, alpha=0.2, concat=True):
        super().__init__()
        self.concat = concat
        self.W = nn.Parameter(torch.empty(in_f, out_f))
        self.a = nn.Parameter(torch.empty(2 * out_f, 1))
        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)
        self.leaky = nn.LeakyReLU(alpha)
        self.drop  = nn.Dropout(dropout)

    def forward(self, h, adj):
        B, N, _ = h.shape
        Wh = h @ self.W
        e  = self.leaky(
            (torch.cat([Wh.unsqueeze(2).expand(B, N, N, -1),
                        Wh.unsqueeze(1).expand(B, N, N, -1)], dim=-1) @ self.a
             ).squeeze(-1)
        )
        e = e.masked_fill((adj == 0).unsqueeze(0).expand(B, -1, -1), -1e9)
        h_prime = self.drop(F.softmax(e, dim=-1)) @ Wh
        return F.elu(h_prime) if self.concat else h_prime


# ── FEATURE GAT (Option 9 — data-driven adj) ─────────────────────────────────
class FeatureGAT(nn.Module):
    """
    Nodes = features (D = n_features = 45).
    Adjacency shape MUST be (n_features, n_features), NOT (hidden_dim, hidden_dim).
    Default: fully-connected. Replaced per fold by set_adj() with a
    data-driven Pearson-correlation adjacency matrix (Option 9).
    """
    def __init__(self, n_features, seq_len, dropout=0.2):
        super().__init__()
        # adj shape: (D, D) where D = number of feature nodes
        self.register_buffer(
            'adj', torch.ones(n_features, n_features) - torch.eye(n_features)
        )
        # GAT operates on each node's T-dimensional feature vector
        self.gat1 = GraphAttentionLayer(seq_len, seq_len, dropout, concat=True)
        self.gat2 = GraphAttentionLayer(seq_len, seq_len, dropout, concat=False)

    def set_adj(self, adj_tensor):
        """Replace default fully-connected adj with correlation-based (D,D) adj."""
        self.adj = adj_tensor.to(self.adj.device)

    def forward(self, x):
        # x  : (B, T, D)
        # x^T: (B, D, T)  → D nodes, each with a T-dim feature vector
        # GAT: (B, D, T)  with adj (D, D)
        # out: (B, D, T)  → transpose back to (B, T, D)
        h = self.gat2(self.gat1(x.transpose(1, 2), self.adj), self.adj)
        return h.transpose(1, 2)


# ── TIME GAT ──────────────────────────────────────────────────────────────────
class TimeGAT(nn.Module):
    """
    Nodes = time-points (T).  Captures long-range temporal dependencies.
    Keeps fully-connected temporal adj (causal structure not assumed).
    """
    def __init__(self, hidden_dim, seq_len, dropout=0.2):
        super().__init__()
        self.register_buffer(
            'adj', torch.ones(seq_len, seq_len) - torch.eye(seq_len)
        )
        self.gat1 = GraphAttentionLayer(hidden_dim, hidden_dim, dropout, concat=True)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim, dropout, concat=False)

    def forward(self, x):
        return self.gat2(self.gat1(x, self.adj), self.adj)


# ── MULTI-HEAD CROSS ATTENTION ─────────────────────────────────────────────────
class MultiHeadCrossAttn(nn.Module):
    """
    Cross-attention bridge between FeatureGAT and TimeGAT outputs.
    Allows each graph branch to query and incorporate information from
    the other — this is the novel DGAT-CrossAttn contribution.
    """
    def __init__(self, d, heads=4):
        super().__init__()
        assert d % heads == 0
        self.h  = heads
        self.hd = d // heads
        self.q   = nn.Linear(d, d)
        self.k   = nn.Linear(d, d)
        self.v   = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(0.1)

    def forward(self, q, kv):
        B, T, D = q.shape
        Q = self.q(q) .view(B, T, self.h, self.hd).transpose(1, 2)
        K = self.k(kv).view(B, T, self.h, self.hd).transpose(1, 2)
        V = self.v(kv).view(B, T, self.h, self.hd).transpose(1, 2)
        attn = self.drop(
            F.softmax(Q @ K.transpose(-2, -1) / math.sqrt(self.hd), dim=-1)
        )
        return self.out((attn @ V).transpose(1, 2).contiguous().view(B, T, D))


# ── DGAT-CrossAttn MODEL ──────────────────────────────────────────────────────
class DGAT_CrossAttn(nn.Module):
    """
    Double Graph Attention Network with Cross-Attention Bridge.

    Architecture:
      Input (B, T, D)
        │
        ▼
      Conv1D(D→H) → BatchNorm → ReLU   [project D=45 features → H=hidden_dim]
        │
        ▼
      SinusoidalPE                      [Option 10: inject absolute time position]
        │
       ┌┴──────────────────┐
       ▼                   ▼
    FeatureGAT(D nodes)  TimeGAT(T nodes)   [Option 9: FeatureGAT uses corr-adj]
       │                   │
       ▼                   ▼
    CrossAttn(F→T)   CrossAttn(T→F)         [Novel: bidirectional cross-attention]
       │                   │
       └────────┬──────────┘
                ▼
           LayerNorm + Residual
                │
           3-way Concat [h_cnn, h_feat, h_time]  → dim: H*3
                │
               GRU → last hidden (H)
                │
             FC1 → ReLU → Dropout
                │
             FC2 → logit (scalar)

    Key shape notes:
      D = n_features = 45  (feature nodes in FeatureGAT)
      T = seq_len    = 24  (time nodes in TimeGAT)
      H = hidden_dim = 64  (hidden dimension after CNN projection)
    """
    def __init__(self, n_features=N_FEATURES, seq_len=SEQ_LEN,
                 hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.name = "DGAT-CrossAttn"
        self.n_features = n_features

        # CNN projection: (B, T, D) → (B, T, H)
        self.conv = nn.Conv1d(n_features, hidden_dim, kernel_size=7, padding=3)
        self.bn   = nn.BatchNorm1d(hidden_dim)

        # Option 10: sinusoidal positional encoding
        self.pe   = SinusoidalPE(hidden_dim, max_len=max(seq_len + 8, 256), dropout=0.1)

        # FeatureGAT: nodes = D original features (45), adj shape (D, D)
        # MUST operate on raw x, NOT post-CNN h, because adj is (D×D)
        self.fgat = FeatureGAT(n_features, seq_len, dropout)
        # Linear to project FeatureGAT output from D-dim → H-dim for cross-attention
        self.proj_feat = nn.Linear(n_features, hidden_dim)

        # TimeGAT: nodes = T time steps (24), adj shape (T, T)
        # Operates on post-CNN h which has H-dim features per time-node
        self.tgat = TimeGAT(hidden_dim, seq_len, dropout)

        # Cross-attention bridges (both branches now in H-dim)
        self.cf2t = MultiHeadCrossAttn(hidden_dim, heads=4)   # Feature → Time
        self.ct2f = MultiHeadCrossAttn(hidden_dim, heads=4)   # Time → Feature
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.ln_t = nn.LayerNorm(hidden_dim)

        # Temporal aggregation: concat [h_cnn, hf, ht] → dim 3H
        self.gru  = nn.GRU(hidden_dim * 3, hidden_dim, batch_first=True)

        # Classifier
        self.fc1  = nn.Linear(hidden_dim, hidden_dim)
        self.fc2  = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def set_feature_adj(self, adj_tensor):
        """Called per fold to update the FeatureGAT correlation adjacency."""
        self.fgat.set_adj(adj_tensor)

    def forward(self, x):
        # x: (B, T, D=45)

        # ── Branch 1: Feature Graph ─────────────────────────────────────────
        # FeatureGAT operates on RAW x (D=45 nodes, adj D×D)
        # Each node = one clinical feature, its T=24 time-series is its signal
        hf = self.fgat(x)              # (B, T, D=45)  corr-adj GAT
        hf = self.proj_feat(hf)        # (B, T, H=64)  project D → H

        # ── Branch 2: Temporal Graph ─────────────────────────────────────────
        # CNN projects D features → H hidden dims, PE injects time position
        h  = F.relu(self.bn(self.conv(x.transpose(1, 2)))).transpose(1, 2)  # (B,T,H)
        h  = self.pe(h)                # (B, T, H)  sinusoidal PE
        ht = self.tgat(h)              # (B, T, H)  time-adj GAT (T nodes, H-dim each)

        # ── Cross-Attention Bridge ───────────────────────────────────────────
        # Both branches are now in H-dim → cross-attention works
        hf = self.ln_f(hf + self.cf2t(hf, ht))   # Feature queries Time
        ht = self.ln_t(ht + self.ct2f(ht, hf))   # Time queries Feature

        # ── Temporal Aggregation + Classification ────────────────────────────
        cat = torch.cat([h, hf, ht], dim=-1)      # (B, T, 3H)
        out = self.gru(cat)[0][:, -1, :]          # last GRU hidden (B, H)
        out = self.drop(F.relu(self.fc1(out)))
        return self.fc2(out).squeeze(-1)           # logit (B,)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# Quick sanity check — print param count breakdown
_demo = DGAT_CrossAttn(n_features=N_FEATURES, seq_len=SEQ_LEN,
                       hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(device)
total = count_params(_demo)
print(f"\n✅ DGAT-CrossAttn")
print(f"   hidden_dim  = {HIDDEN_DIM}")
print(f"   n_features  = {N_FEATURES}")
print(f"   seq_len     = {SEQ_LEN}")
print(f"   Total params= {total:,}")
del _demo


# ── TRAINING FUNCTIONS ────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, ema=None):
    model.train()
    total = 0.0
    for X, y in tqdm(loader, desc="  train", leave=False):
        X, y = X.to(device), y.to(device).squeeze(1)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        total += loss.item()
    return total / len(loader)


def compute_metrics(probs, targets):
    """
    Compute all classification metrics.
    Threshold is chosen as the value that maximises F1 on the validation set.
    """
    p_arr = np.array(probs)
    t_arr = np.array(targets)
    auroc = roc_auc_score(t_arr, p_arr)
    auprc = average_precision_score(t_arr, p_arr)
    # Find threshold that maximises F1
    prec_c, rec_c, thresholds = precision_recall_curve(t_arr, p_arr)
    f1_scores = np.where((prec_c + rec_c) == 0, 0,
                         2 * prec_c * rec_c / (prec_c + rec_c + 1e-9))
    best_idx   = np.argmax(f1_scores[:-1])   # last point has no threshold
    best_thresh = float(thresholds[best_idx])
    preds = (p_arr >= best_thresh).astype(int)
    prec  = precision_score(t_arr, preds, zero_division=0)
    rec   = recall_score(t_arr, preds, zero_division=0)
    f1    = f1_score(t_arr, preds, zero_division=0)
    return dict(auroc=auroc, auprc=auprc,
                precision=prec, recall=rec, f1=f1,
                threshold=best_thresh)


@torch.no_grad()
def eval_epoch(model, loader, criterion, ema=None):
    model.eval()
    total, probs, tgts = 0.0, [], []
    if ema is not None:
        ema.apply_to(model)
    for X, y in tqdm(loader, desc="  val  ", leave=False):
        X, y = X.to(device), y.to(device).squeeze(1)
        lg = model(X)
        total += criterion(lg, y).item()
        probs.extend(torch.sigmoid(lg).cpu().numpy())
        tgts.extend(y.cpu().numpy())
    if ema is not None:
        ema.restore(model)
    p = np.array(probs); t = np.array(tgts)
    auroc = roc_auc_score(t, p)
    auprc = average_precision_score(t, p)
    return total / len(loader), auroc, auprc, p, t


def train_one_fold(model, tr_ldr, vl_ldr, criterion, fold_idx):
    optimizer = optim.Adam(model.parameters(), lr=LR_DGAT, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5)
    os.makedirs(SAVE_DIR, exist_ok=True)
    ckpt = os.path.join(SAVE_DIR, f"dgat_crossattn_fold{fold_idx+1}.pth")

    best, patience_ctr = 0.0, 0
    hist = {'train_loss': [], 'val_loss': [], 'val_auroc': [], 'val_auprc': []}
    best_probs = best_targets = None

    ema = EMA(model, decay=EMA_DECAY) if USE_EMA else None

    for ep in range(NUM_EPOCHS):
        t0  = time.time()
        trl = train_epoch(model, tr_ldr, optimizer, criterion, ema=ema)
        vll, auroc, auprc, probs, tgts = eval_epoch(model, vl_ldr, criterion, ema=ema)
        scheduler.step(auprc)

        hist['train_loss'].append(trl)
        hist['val_loss'].append(vll)
        hist['val_auroc'].append(auroc)
        hist['val_auprc'].append(auprc)

        improved = auprc > best
        marker   = " ◀ best" if improved else ""
        print(f"    Epoch {ep+1:2d}/{NUM_EPOCHS}  "
              f"tr={trl:.4f}  vl={vll:.4f}  "
              f"AUROC={auroc:.4f}  AUPRC={auprc:.4f}  "
              f"({time.time()-t0:.1f}s){marker}")

        if improved:
            best = auprc; best_probs = probs; best_targets = tgts
            patience_ctr = 0
            torch.save({'state': model.state_dict(),
                        'auroc': float(auroc),
                        'auprc': float(auprc)}, ckpt)
        else:
            patience_ctr += 1
            if patience_ctr >= EARLY_STOP_PAT:
                print(f"    Early stop at epoch {ep+1}.")
                break

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck['state'])

    # Full metrics on best checkpoint predictions
    fold_metrics = compute_metrics(best_probs, best_targets)
    _sep = '─' * 58
    print(f"\n  {_sep}")
    print(f"  Fold {fold_idx+1} Best Checkpoint Metrics")
    print(f"  {_sep}")
    print(f"  AUROC     : {fold_metrics['auroc']:.4f}")
    print(f"  AUPRC     : {fold_metrics['auprc']:.4f}")
    print(f"  Precision : {fold_metrics['precision']:.4f}  (at threshold={fold_metrics['threshold']:.3f})")
    print(f"  Recall    : {fold_metrics['recall']:.4f}")
    print(f"  F1 Score  : {fold_metrics['f1']:.4f}")
    print(f"  {_sep}")

    return hist, best_probs, best_targets, ck['auroc'], ck['auprc'], fold_metrics


# ── CROSS-VALIDATION LOOP ─────────────────────────────────────────────────────
def run_cv(pw, pl, phe, cv_splits, criterion):
    SEP = '═' * 60
    print(f"\n{SEP}")
    print(f"  Model: DGAT-CrossAttn")
    print(f"  seq_len={SEQ_LEN}h  lookahead={LOOKAHEAD}h  "
          f"lr={LR_DGAT}  gamma={FOCAL_GAMMA}")
    print(f"{SEP}")

    fold_aurocs, fold_auprcs  = [], []
    fold_precs,  fold_recs    = [], []
    fold_f1s,    fold_metrics = [], []
    all_probs, all_targets, histories = [], [], []

    for fi, (tr_ids, vl_ids) in enumerate(cv_splits):
        print(f"\n  ── Fold {fi+1}/{N_FOLDS} ──")
        X_tr, y_tr = assemble_fold(pw, pl, tr_ids)
        X_vl, y_vl = assemble_fold(pw, pl, vl_ids)

        scaler, X_tr = fit_normalize(X_tr)
        X_vl = apply_normalize(scaler, X_vl)

        # Option 9: data-driven feature correlation adjacency
        corr_adj = build_correlation_adj(X_tr, threshold=CORR_THRESHOLD)

        pw_val = compute_pos_weight(y_tr)
        print(f"    windows  train={len(y_tr):,} (+{int(y_tr.sum())})  "
              f"val={len(y_vl):,} (+{int(y_vl.sum())})  pos_weight={pw_val:.1f}")

        tr_ldr, vl_ldr = make_loaders(X_tr, y_tr, X_vl, y_vl, BATCH_SIZE)

        model = DGAT_CrossAttn(
            n_features=N_FEATURES, seq_len=SEQ_LEN,
            hidden_dim=HIDDEN_DIM, dropout=DROPOUT
        ).to(device)
        model.set_feature_adj(corr_adj)

        hist, probs, tgts, ba, bap, fm = train_one_fold(
            model, tr_ldr, vl_ldr, criterion, fi)

        fold_aurocs.append(ba)
        fold_auprcs.append(bap)
        fold_precs.append(fm['precision'])
        fold_recs.append(fm['recall'])
        fold_f1s.append(fm['f1'])
        fold_metrics.append(fm)
        all_probs.append(probs)
        all_targets.append(tgts)
        histories.append(hist)

    # ── Per-fold summary table ────────────────────────────────────────────────
    SEP2 = '═' * 72
    print(f"\n{SEP2}")
    print(f"  {'Fold':<6} {'AUROC':>8} {'AUPRC':>8} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>8} {'Thresh':>8}")
    print(f"  {'─'*66}")
    for fi, fm in enumerate(fold_metrics):
        print(f"  Fold {fi+1:<2}  "
              f"{fm['auroc']:>8.4f}  "
              f"{fm['auprc']:>8.4f}  "
              f"{fm['precision']:>10.4f}  "
              f"{fm['recall']:>8.4f}  "
              f"{fm['f1']:>8.4f}  "
              f"{fm['threshold']:>8.3f}")
    print(f"  {'─'*66}")

    # Aggregate over all fold predictions for overall metrics
    all_p = np.concatenate(all_probs)
    all_t = np.concatenate(all_targets)
    overall = compute_metrics(all_p, all_t)

    ma, sa = np.mean(fold_aurocs), np.std(fold_aurocs)
    mp, sp = np.mean(fold_auprcs), np.std(fold_auprcs)
    mpr, spr = np.mean(fold_precs), np.std(fold_precs)
    mr,  sr  = np.mean(fold_recs),  np.std(fold_recs)
    mf,  sf  = np.mean(fold_f1s),   np.std(fold_f1s)

    print(f"  Mean    "
          f"{ma:>8.4f}  "
          f"{mp:>8.4f}  "
          f"{mpr:>10.4f}  "
          f"{mr:>8.4f}  "
          f"{mf:>8.4f}")
    print(f"  Std     "
          f"{sa:>8.4f}  "
          f"{sp:>8.4f}  "
          f"{spr:>10.4f}  "
          f"{sr:>8.4f}  "
          f"{sf:>8.4f}")
    print(f"  {SEP2}")
    print(f"  Overall (all folds pooled):")
    print(f"    AUROC={overall['auroc']:.4f}  AUPRC={overall['auprc']:.4f}  "
          f"Precision={overall['precision']:.4f}  Recall={overall['recall']:.4f}  "
          f"F1={overall['f1']:.4f}  (threshold={overall['threshold']:.3f})")
    print(f"  {SEP2}")
    print(f"  Config: k={LOOKAHEAD}h lookahead | seq_len={SEQ_LEN}h | "
          f"neg:pos≤{NEG_POS_RATIO}:1 | gamma={FOCAL_GAMMA}")
    print(f"  {SEP2}")

    return dict(
        mean_auroc=ma, std_auroc=sa,
        mean_auprc=mp, std_auprc=sp,
        mean_precision=mpr, std_precision=spr,
        mean_recall=mr,    std_recall=sr,
        mean_f1=mf,        std_f1=sf,
        overall=overall,
        fold_aurocs=fold_aurocs, fold_auprcs=fold_auprcs,
        fold_precs=fold_precs,   fold_recs=fold_recs, fold_f1s=fold_f1s,
        histories=histories, all_probs=all_probs, all_targets=all_targets
    )


# ── PLOTS ─────────────────────────────────────────────────────────────────────
def plot_results(result):
    os.makedirs(SAVE_DIR, exist_ok=True)
    color = "#D0021B"

    plt.rcParams.update({
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 110
    })

    # ── 1. Learning curves (per fold) ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    fig.suptitle(f'DGAT-CrossAttn  Learning Curves  '
                 f'(k={LOOKAHEAD}h, seq={SEQ_LEN}h)', fontsize=12)
    keys   = ['train_loss', 'val_loss', 'val_auroc', 'val_auprc']
    titles = ['Train Loss',  'Val Loss',  'AUROC',     'AUPRC']
    for col, (key, title) in enumerate(zip(keys, titles)):
        ax = axes[col]
        for fi, h in enumerate(result['histories']):
            ax.plot(h[key], color=color, alpha=0.3 + 0.15 * fi,
                    label=f"F{fi+1}" if col == 0 else None)
        ax.set_title(title, fontsize=10)
        if col == 0: ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/learning_curves.png", bbox_inches='tight')
    plt.show(); plt.close()

    # ── 2. ROC + PR curves ────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f'DGAT-CrossAttn  ROC & PR  (k={LOOKAHEAD}h lookahead)', fontsize=12)

    p = np.concatenate(result['all_probs'])
    t = np.concatenate(result['all_targets'])
    pos_rate = t.mean()

    fpr, tpr, _ = roc_curve(t, p)
    prec, rec, _ = precision_recall_curve(t, p)

    ax1.plot(fpr, tpr, color=color, lw=2,
             label=f"AUROC = {result['mean_auroc']:.4f} ± {result['std_auroc']:.4f}")
    ax1.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax1.set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC Curve')
    ax1.legend(fontsize=9)

    ax2.plot(rec, prec, color=color, lw=2,
             label=f"AUPRC = {result['mean_auprc']:.4f} ± {result['std_auprc']:.4f}")
    ax2.axhline(pos_rate, color='k', ls='--', lw=1,
                label=f'Random baseline ({pos_rate:.3f})')
    ax2.set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curve')
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/roc_pr.png", bbox_inches='tight')
    plt.show(); plt.close()

    # ── 3. Per-fold bar chart ─────────────────────────────────────────────────
    folds = [f"Fold {i+1}" for i in range(N_FOLDS)]
    x = np.arange(N_FOLDS); w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, result['fold_aurocs'], w, color=color, alpha=0.85,
           label='AUROC', capsize=4)
    ax.bar(x + w/2, result['fold_auprcs'], w, color=color, alpha=0.4,
           label='AUPRC', hatch='//', capsize=4)
    for i, (a, p_) in enumerate(zip(result['fold_aurocs'], result['fold_auprcs'])):
        ax.text(i - w/2, a + 0.003, f"{a:.3f}", ha='center', fontsize=9, fontweight='bold')
        ax.text(i + w/2, p_ + 0.003, f"{p_:.3f}", ha='center', fontsize=9)
    ax.axhline(result['mean_auroc'], color=color, ls='--', lw=1.5, alpha=0.7,
               label=f"Mean AUROC={result['mean_auroc']:.4f}")
    ax.axhline(result['mean_auprc'], color=color, ls=':', lw=1.5, alpha=0.5,
               label=f"Mean AUPRC={result['mean_auprc']:.4f}")
    ax.set_xticks(x); ax.set_xticklabels(folds, fontsize=11)
    ax.set(ylabel='Score', ylim=(0, 1.05), title='DGAT-CrossAttn — Per-Fold Results')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/per_fold_bar.png", bbox_inches='tight')
    plt.show(); plt.close()

    print(f"\n  Plots saved → {SAVE_DIR}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
# Step 1: Load & prepare all data
# Note: SUBSET_FRACTION is no longer a parameter — neg capping handles it
pw, pl, pids, phe, cv_splits = prepare_dataset(
    DATA_DIRS, SEQ_LEN, LOOKAHEAD, N_FOLDS, SEED)

# Global focal loss (uses overall pos_weight for alpha)
all_y     = np.concatenate(pl)
criterion = make_focal_loss(compute_pos_weight(all_y), FOCAL_GAMMA)

# Step 2: Run 5-fold CV (single model)
result = run_cv(pw, pl, phe, cv_splits, criterion)

# Step 3: Plots
plot_results(result)

# Step 4: Save summary
os.makedirs(SAVE_DIR, exist_ok=True)
summary = {k: v for k, v in result.items()
           if k not in ('all_probs', 'all_targets', 'histories')}
with open(f"{SAVE_DIR}/dgat_crossattn_result.json", 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n[Done] Results saved to {SAVE_DIR}/dgat_crossattn_result.json")
print(f"  AUROC     = {result['mean_auroc']:.4f} ± {result['std_auroc']:.4f}")
print(f"  AUPRC     = {result['mean_auprc']:.4f} ± {result['std_auprc']:.4f}")
print(f"  Precision = {result['mean_precision']:.4f} ± {result['std_precision']:.4f}")
print(f"  Recall    = {result['mean_recall']:.4f} ± {result['std_recall']:.4f}")
print(f"  F1 Score  = {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
