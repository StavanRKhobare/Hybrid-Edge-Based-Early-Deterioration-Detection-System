"""
DGAT-CrossAttn  ·  Model Architecture & Inference Engine
========================================================
Exact replica of the architecture used during training so that
saved checkpoint state-dicts can be loaded without modification.
"""

import math, os, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Constants ─────────────────────────────────────────────────────────────────
N_FEATURES  = 40
SEQ_LEN     = 12
HIDDEN_DIM  = 128
DROPOUT     = 0.2

FEATURE_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
    "PTT", "WBC", "Fibrinogen", "Platelets",
    "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS",
]

VITAL_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
    "Glucose", "Lactate", "Creatinine", "WBC", "Platelets",
]

# ── Model Components ─────────────────────────────────────────────────────────

class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2, alpha=0.2, concat=True):
        super().__init__()
        self.concat = concat
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        self.a = nn.Parameter(torch.empty(2 * out_features, 1))
        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)
        self.leaky = nn.LeakyReLU(alpha)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, adj):
        B, N, _ = h.shape
        Wh = h @ self.W
        Wh_i = Wh.unsqueeze(2).expand(B, N, N, -1)
        Wh_j = Wh.unsqueeze(1).expand(B, N, N, -1)
        e = self.leaky(torch.cat([Wh_i, Wh_j], dim=-1) @ self.a).squeeze(-1)
        e = e.masked_fill((adj == 0).unsqueeze(0).expand(B, -1, -1), -1e9)
        attn = self.drop(F.softmax(e, dim=-1))
        h_prime = attn @ Wh
        return F.elu(h_prime) if self.concat else h_prime


class FeatureGAT(nn.Module):
    """Nodes = features (D), each node vector spans T time steps."""
    def __init__(self, hidden_dim, seq_len, dropout=0.2):
        super().__init__()
        adj = torch.ones(hidden_dim, hidden_dim) - torch.eye(hidden_dim)
        self.register_buffer("adj", adj)
        self.gat1 = GraphAttentionLayer(seq_len, seq_len, dropout, concat=True)
        self.gat2 = GraphAttentionLayer(seq_len, seq_len, dropout, concat=False)

    def forward(self, x):
        h = x.transpose(1, 2)
        h = self.gat1(h, self.adj)
        h = self.gat2(h, self.adj)
        return h.transpose(1, 2)


class TimeGAT(nn.Module):
    """Nodes = time points (T), each node vector is D-dim."""
    def __init__(self, hidden_dim, seq_len, dropout=0.2):
        super().__init__()
        adj = torch.ones(seq_len, seq_len) - torch.eye(seq_len)
        self.register_buffer("adj", adj)
        self.gat1 = GraphAttentionLayer(hidden_dim, hidden_dim, dropout, concat=True)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim, dropout, concat=False)

    def forward(self, x):
        h = self.gat1(x, self.adj)
        h = self.gat2(h, self.adj)
        return h


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, hidden_dim, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(0.1)

    def forward(self, q, kv):
        B, T, D = q.shape
        Q = self.q(q).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k(kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v(kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)


# ── Full Model ────────────────────────────────────────────────────────────────

class DGAT_CrossAttn(nn.Module):
    """
    DGAT + Novel Cross-Attention Bridge.
    FeatureGAT and TimeGAT outputs attend to each other before GRU.
    """
    def __init__(self, n_features=40, seq_len=12, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.name = "DGAT-CrossAttn"
        self.conv1d      = nn.Conv1d(n_features, hidden_dim, kernel_size=7, padding=3)
        self.bn_cnn      = nn.BatchNorm1d(hidden_dim)
        self.feature_gat = FeatureGAT(hidden_dim, seq_len, dropout)
        self.time_gat    = TimeGAT(hidden_dim, seq_len, dropout)
        self.cross_f2t   = MultiHeadCrossAttention(hidden_dim, n_heads=4)
        self.cross_t2f   = MultiHeadCrossAttention(hidden_dim, n_heads=4)
        self.ln          = nn.LayerNorm(hidden_dim)
        self.gru         = nn.GRU(hidden_dim * 3, hidden_dim, num_layers=1, batch_first=True)
        self.fc1         = nn.Linear(hidden_dim, hidden_dim)
        self.fc2         = nn.Linear(hidden_dim, 1)
        self.drop        = nn.Dropout(dropout)
        self.relu        = nn.ReLU()

    def forward(self, x):
        h = self.relu(self.bn_cnn(self.conv1d(x.transpose(1, 2)))).transpose(1, 2)
        h_feat = self.feature_gat(h)
        h_time = self.time_gat(h)
        h_feat = self.ln(h_feat + self.cross_f2t(q=h_feat, kv=h_time))
        h_time = self.ln(h_time + self.cross_t2f(q=h_time, kv=h_feat))
        h_cat = torch.cat([h, h_feat, h_time], dim=-1)
        gru_out, _ = self.gru(h_cat)
        out = self.drop(self.relu(self.fc1(gru_out[:, -1, :])))
        return self.fc2(out).squeeze(-1)


# ── Inference Engine ──────────────────────────────────────────────────────────

class InferenceEngine:
    """Loads the 5-fold ensemble and provides prediction helpers."""

    def __init__(self, model_dir, train_data_dir, device="cpu"):
        self.device = torch.device(device)
        self.model_dir = model_dir
        self.train_data_dir = train_data_dir
        self.models = []
        self.mean = None
        self.std = None
        self._load_ensemble()
        self._compute_normalization_stats()

    # ── private helpers ───────────────────────────────────────────────────

    def _load_ensemble(self):
        for i in range(1, 6):
            path = os.path.join(self.model_dir, f"DGAT-CrossAttn_fold{i}.pth")
            model = DGAT_CrossAttn(N_FEATURES, SEQ_LEN, HIDDEN_DIM, DROPOUT)
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            model.load_state_dict(ckpt["state"])
            model.to(self.device)
            model.eval()
            self.models.append(model)
        print(f"  > Loaded 5-fold ensemble from {self.model_dir}")

    def _compute_normalization_stats(self):
        """Compute mean/std from a sample of training data."""
        psv_dir = os.path.join(self.train_data_dir, "training")
        if not os.path.isdir(psv_dir):
            psv_dir = self.train_data_dir
        files = sorted(glob.glob(os.path.join(psv_dir, "*.psv")))
        sample = files[: min(500, len(files))]
        chunks = []
        for f in sample:
            df = pd.read_csv(f, sep="|")
            chunks.append(df[FEATURE_COLUMNS].values)
        data = np.vstack(chunks)
        mean = np.nanmean(data, axis=0).astype(np.float32)
        std = np.nanstd(data, axis=0).astype(np.float32)
        # Fill any features that were 100% NaN with 0 mean and 1 std
        self.mean = np.nan_to_num(mean, nan=0.0)
        self.std = np.nan_to_num(std, nan=1.0)
        self.std[self.std < 1e-6] = 1.0
        print(f"  > Normalization stats from {len(sample)} patients")

    # ── public API ────────────────────────────────────────────────────────

    def load_patient(self, filepath):
        """Read a PSV file and return (features, labels, raw_df)."""
        df = pd.read_csv(filepath, sep="|")
        feats = df[FEATURE_COLUMNS].copy()
        feats = feats.ffill().fillna(0.0)
        features = feats.values.astype(np.float32)

        labels = None
        if "SepsisLabel" in df.columns:
            labels = df["SepsisLabel"].values.astype(int)

        return features, labels, df

    def make_windows(self, features):
        """Create overlapping windows of length SEQ_LEN."""
        T = len(features)
        if T < SEQ_LEN:
            padded = np.zeros((SEQ_LEN, N_FEATURES), dtype=np.float32)
            padded[-T:] = features
            return np.expand_dims(padded, 0)
        windows = np.array(
            [features[i : i + SEQ_LEN] for i in range(T - SEQ_LEN + 1)],
            dtype=np.float32,
        )
        return windows

    def normalize(self, features):
        return (features - self.mean) / self.std

    @torch.no_grad()
    def predict_patient(self, filepath):
        """Run ensemble inference on a single patient file."""
        features, labels, df = self.load_patient(filepath)
        normed = self.normalize(features)
        windows = self.make_windows(normed)
        X = torch.FloatTensor(windows).to(self.device)

        all_probs = []
        for model in self.models:
            logits = model(X)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
        mean_probs = np.mean(all_probs, axis=0)

        max_prob = float(np.max(mean_probs))
        risk = self._risk_level(max_prob)
        pid = os.path.splitext(os.path.basename(filepath))[0]

        # Build vitals dict for frontend charts
        vitals = {}
        for col in VITAL_COLUMNS:
            vals = df[col].tolist()
            vitals[col] = [None if (isinstance(v, float) and np.isnan(v)) else float(v) for v in vals]

        return {
            "patient_id": str(pid),
            "confidence": float(round(max_prob, 4)),
            "risk_level": str(risk),
            "prediction": "Sepsis" if max_prob > 0.5 else "No Sepsis",
            "num_timesteps": int(len(df)),
            "timestep_probs": [float(round(p, 4)) for p in mean_probs],
            "ground_truth": [int(x) for x in labels] if labels is not None else None,
            "vitals": vitals,
            "demographics": {
                "Age": float(df["Age"].iloc[0]) if pd.notna(df["Age"].iloc[0]) else None,
                "Gender": "Male" if df["Gender"].iloc[0] == 1 else "Female",
                "HospAdmTime": float(df["HospAdmTime"].iloc[0]) if pd.notna(df["HospAdmTime"].iloc[0]) else None,
                "ICU_Stay_Hours": int(df["ICULOS"].iloc[-1]) if pd.notna(df["ICULOS"].iloc[-1]) else 0,
            },
        }

    def predict_batch(self, data_dir, max_patients=200):
        """Run inference on a folder of PSV files."""
        psv_subdir = None
        for sub in os.listdir(data_dir):
            full = os.path.join(data_dir, sub)
            if os.path.isdir(full):
                psv_subdir = full
                break
        if psv_subdir is None:
            psv_subdir = data_dir

        files = sorted(glob.glob(os.path.join(psv_subdir, "*.psv")))
        files = files[:max_patients]

        results = []
        all_probs_list = []
        all_labels_list = []

        for filepath in files:
            try:
                res = self.predict_patient(filepath)
                results.append({
                    "patient_id": res["patient_id"],
                    "confidence": res["confidence"],
                    "prediction": res["prediction"],
                    "risk_level": res["risk_level"],
                    "ground_truth": int(max(res["ground_truth"])) if res["ground_truth"] else None,
                    "icu_hours": res["num_timesteps"],
                })
                all_probs_list.append(res["confidence"])
                if res["ground_truth"] is not None:
                    all_labels_list.append(int(max(res["ground_truth"])))
            except Exception as e:
                print(f"  ! Error on {filepath}: {e}")

        # Compute aggregate metrics
        metrics = {"total": len(results)}
        probs_arr = np.array(all_probs_list)
        preds_arr = (probs_arr > 0.5).astype(int)

        if all_labels_list:
            from sklearn.metrics import roc_auc_score, average_precision_score
            labels_arr = np.array(all_labels_list)
            metrics["sepsis_count"] = int(labels_arr.sum())
            metrics["no_sepsis_count"] = int((1 - labels_arr).sum())
            tp = int(((preds_arr == 1) & (labels_arr == 1)).sum())
            fp = int(((preds_arr == 1) & (labels_arr == 0)).sum())
            tn = int(((preds_arr == 0) & (labels_arr == 0)).sum())
            fn = int(((preds_arr == 0) & (labels_arr == 1)).sum())
            metrics["confusion"] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
            if len(np.unique(labels_arr)) > 1:
                metrics["auroc"] = round(float(roc_auc_score(labels_arr, probs_arr)), 4)
                metrics["auprc"] = round(float(average_precision_score(labels_arr, probs_arr)), 4)
            acc = (tp + tn) / max(tp + fp + tn + fn, 1)
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            metrics["accuracy"] = round(acc, 4)
            metrics["sensitivity"] = round(sens, 4)
            metrics["specificity"] = round(spec, 4)

        # Score distribution histogram
        hist, edges = np.histogram(probs_arr, bins=20, range=(0, 1))
        metrics["histogram"] = {
            "counts": hist.tolist(),
            "edges": [round(float(e), 2) for e in edges],
        }

        return {"metrics": metrics, "patients": results}

    @staticmethod
    def _risk_level(prob):
        if prob < 0.3:
            return "Low"
        if prob < 0.6:
            return "Moderate"
        if prob < 0.8:
            return "High"
        return "Critical"

    @staticmethod
    def _safe(val):
        if isinstance(val, float) and np.isnan(val):
            return None
        return val


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
