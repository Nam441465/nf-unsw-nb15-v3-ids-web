#!/usr/bin/env python3
"""
demo_web_app.py
Interactive 3-Stage Benchmark Explorer & Full-Pipeline Live Simulation Web App
for Network Intrusion Detection on NF-UNSW-NB15-v3 (IT3150 — Nguyen Hai Nam).

Includes ALL 18 trained models across 3 stages:
  - Stage 1 & 2 (Paper-Ratio & Mixed Stress Test):
      * 5 M1 Random Forest detectors (Without SMOTE) + OR-Ensemble
      * 5 M1 Random Forest detectors (With SMOTE 1:1) + OR-Ensemble
      * 5 M2 Binary XGBoost detectors (Paper-Ratio) + OR-Ensemble
  - Stage 3 (Full-Dedup 10-Class Classification):
      * M3 XGBoost (10-Class) [Primary Model]
      * Random Forest (10-Class)
      * Multinomial Logistic Regression (10-Class)

Runs natively inside `project2/` OR standalone inside Hugging Face Spaces Docker (`hf_space/`).
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import joblib
import numpy as np
import pandas as pd

TARGET_ATTACKS = ["DoS", "Exploits", "Backdoor", "Analysis", "Reconnaissance"]
MULTICLASS_NAMES = [
    "Benign",
    "Exploits",
    "Fuzzers",
    "Reconnaissance",
    "Generic",
    "DoS",
    "Backdoor",
    "Shellcode",
    "Analysis",
    "Worms",
]
MULTICLASS_TO_ID = {name: i for i, name in enumerate(MULTICLASS_NAMES)}
ATTACK_NAME_LOWER_MAP = {name.lower(): idx for idx, name in enumerate(MULTICLASS_NAMES)}

FEATURE_COLUMNS_47 = [
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]

LEAKAGE_DROP_COLS = {
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "MIN_TTL",
    "MAX_TTL",
}

PROTO_MAP = {6: "TCP", 17: "UDP", 1: "ICMP", 47: "GRE", 58: "ICMPv6", 89: "OSPF"}

MC_MODEL_SPECS = [
    ("xgb_10", "M3 XGBoost (10 lớp)"),
    ("rf_10", "Random Forest (10 lớp)"),
    ("logreg_10", "Logistic Regression (10 lớp)"),
]
MC_KEY_TO_IDX = {k: i for i, (k, _) in enumerate(MC_MODEL_SPECS)}

BINARY_GROUPS = [
    ("m2_xgb", "M2 XGBoost nhị phân (Paper-Ratio)"),
    ("m1_rf_nosmote", "M1 RF Without SMOTE (Paper-Ratio)"),
    ("m1_rf_smote", "M1 RF With SMOTE 1:1 (Paper-Ratio)"),
]

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_UPLOAD_ROWS = 50_000


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def _read_csv_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    df = df.replace([np.inf, -np.inf], np.nan)
    raw_records = df.to_dict("records")
    clean_records = [
        {
            k: (None if (v is None or (isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v)))) else v)
            for k, v in row.items()
        }
        for row in raw_records
    ]
    return json.loads(json.dumps(clean_records, default=_json_default, allow_nan=False))


def _load_confusion_csv(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"labels": list(MULTICLASS_NAMES), "cols": list(MULTICLASS_NAMES), "matrix": []}
    df = pd.read_csv(path)
    row_col = df.columns[0]
    labels = [str(x) for x in df[row_col].tolist()]
    value_cols = [str(c) for c in df.columns[1:]]
    matrix = [[0 if pd.isna(r[c]) else r[c] for c in value_cols] for _, r in df.iterrows()]
    return {"labels": labels, "cols": value_cols, "matrix": json.loads(json.dumps(matrix, default=_json_default))}


def _compute_mc_metrics(cm: np.ndarray, y_true_slice: np.ndarray, y_pred_slice: np.ndarray) -> dict[str, Any]:
    n = int(len(y_true_slice))
    if n == 0:
        return {
            "accuracy": None,
            "macro_f1": None,
            "target5_f1": None,
            "benign_total": 0,
            "benign_fp": 0,
            "benign_fpr_pct": None,
            "attack_total": 0,
            "attack_caught": 0,
            "attack_recall_pct": None,
        }

    acc = float(np.mean(y_true_slice == y_pred_slice))
    tp_vec = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)

    present = support > 0
    f1s = np.zeros(len(MULTICLASS_NAMES), dtype=np.float64)
    denom = 2.0 * tp_vec + (pred_cnt - tp_vec) + (support - tp_vec)
    valid = denom > 0
    f1s[valid] = (2.0 * tp_vec[valid]) / denom[valid]
    macro_f1 = float(np.mean(f1s[present])) if np.any(present) else None

    t5_ids = [MULTICLASS_TO_ID[a] for a in TARGET_ATTACKS if support[MULTICLASS_TO_ID[a]] > 0]
    t5_f1 = float(np.mean(f1s[t5_ids])) if t5_ids else None

    ben_total = int(support[0])
    ben_fp = int(ben_total - tp_vec[0]) if ben_total > 0 else 0
    ben_fpr = round(ben_fp / ben_total * 100.0, 4) if ben_total > 0 else None

    atk_mask = y_true_slice != 0
    atk_total = int(np.sum(atk_mask))
    atk_caught = int(np.sum(y_pred_slice[atk_mask] != 0)) if atk_total > 0 else 0
    atk_rec = round(atk_caught / atk_total * 100.0, 2) if atk_total > 0 else None

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4) if macro_f1 is not None else None,
        "target5_f1": round(t5_f1, 4) if t5_f1 is not None else None,
        "benign_total": ben_total,
        "benign_fp": ben_fp,
        "benign_fpr_pct": ben_fpr,
        "attack_total": atk_total,
        "attack_caught": atk_caught,
        "attack_recall_pct": atk_rec,
    }


def _resolve_paths() -> dict[str, Path]:
    here = Path(__file__).resolve().parent
    if (here / "assets").exists():
        assets = here / "assets"
        return {
            "mode": Path("hf_space"),
            "web_demo": assets / "web_demo",
            "figures": assets / "figures",
            "results": assets / "results",
        }
    root = here.parent
    return {
        "mode": Path("project2"),
        "web_demo": root / "data" / "web_demo",
        "figures": root / "results" / "final_summary" / "figures",
        "results": root / "results",
    }


FIGURE_CATALOG = [
    ("fig2_2_ttl_vs_clean_gain", "Hình 2.1: Kiểm toán rò rỉ TTL (49 cột có TTL vs 47 cột sạch)", "stage0"),
    ("fig2_1_class_distribution_dedup", "Hình 2.2: Quy mô 10 lớp và tỷ lệ khử trùng lặp trên Full-Dedup", "stage0"),
    ("fig3_1_pipeline_architecture", "Hình 3.1: Kiến trúc quy trình thực nghiệm ba giai đoạn", "stage0"),
    ("comparison_f1_paper_ratio_rf_vs_xgb", "Hình 4.1: Đối chứng F1 giữa M1 (RF) và M2 (XGBoost) trên Paper-Ratio", "stage1"),
    ("summary_f1_without_vs_with_smote", "Hình 4.2: Ảnh hưởng SMOTE 1:1 tới F1 của M1 Random Forest", "stage1"),
    ("fig4_3_rf_k_and_threshold_grid", "Hình 4.3: Diễn biến F1 theo k và tác động lưới ngưỡng FineGrid", "stage1"),
    ("fig4_4_filtered_vs_mixed_collapse", "Hình 4.4: Sụp đổ F1 từ lọc lớp (Filtered) sang hỗn hợp (Mixed 478k)", "stage2"),
    ("heatmap_cross_attack_far_rf_vs_xgb", "Hình 4.5: Ma trận tỷ lệ cảnh báo chéo (%) giữa 9 họ tấn công", "stage2"),
    ("fig4_6_xgb_cv_12_candidates", "Hình 4.6: Xếp hạng 12 tổ hợp siêu tham số M3 XGBoost (3-fold CV)", "stage3"),
    ("comparison_mixed_478k_5targets_before_vs_after", "Hình 4.7: Đối chiếu 5 lớp mục tiêu trước và sau khi đa lớp hóa", "stage3"),
    ("fig4_8_multiclass_3baselines_comparison", "Hình 4.8: So sánh 3 mô hình 10 lớp (LogReg, RF, M3 XGBoost)", "stage3"),
    ("fig4_9_runtime_size_fpr_tradeoff", "Hình 4.9: Đánh đổi dung lượng, báo giả Benign và tốc độ suy luận", "stage3"),
    ("confusion_matrix_10x10_heatmap", "Hình 4.10: Ma trận nhầm lẫn chuẩn hóa 10×10 của M3 XGBoost", "stage3"),
    ("fig4_11_top15_gain_and_v3_iat", "Hình 4.11: Top 15 đặc trưng Gain cao nhất và 8 cột IAT v3", "stage3"),
    ("fig4_12_error_upper_bound_gap", "Hình 4.12: Cận trên Recall lý thuyết vs Recall thực tế và Gap", "stage3"),
]


def _should_load_rf_10() -> bool:
    val = os.environ.get("LOAD_RF_10", "").strip().lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    # Auto-disable 66MB RF 10-class model (~600MB unpacked RAM) on Render 512MB free tier
    return not bool(os.environ.get("RENDER"))


class AppState:
    """Preloads models across Stage 1-3, compact demo samples, and published evidence tables."""

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.paths = _resolve_paths()
        res_dir = self.paths["results"]
        demo_dir = self.paths["web_demo"]
        fig_dir = self.paths["figures"]
        self.load_rf_10 = _should_load_rf_10()

        self.feature_cols = list(FEATURE_COLUMNS_47)
        self.feat_index = {c: i for i, c in enumerate(self.feature_cols)}

        # Map figure keys -> existing files
        self.allowed_figures = {
            k: fig_dir / f"{k}.png"
            for k, _title, _stage in FIGURE_CATALOG
            if (fig_dir / f"{k}.png").exists()
        }

        # 1. Load Stage 3 (3 Multiclass 10-class models; details always loaded for Tab 1)
        mc_dirs = {
            "xgb_10": res_dir / "multiclass_xgb",
            "rf_10": res_dir / "multiclass_baselines" / "rf",
            "logreg_10": res_dir / "multiclass_baselines" / "logreg",
        }
        self.mc_models: dict[str, dict[str, Any]] = {}
        self.mc_details: dict[str, dict[str, Any]] = {}
        self.live_mc_specs: list[tuple[str, str]] = []
        for mkey, label in MC_MODEL_SPECS:
            mdir = mc_dirs[mkey]
            tdir = mdir / "tables"
            metrics = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
            if mkey != "rf_10" or self.load_rf_10:
                self.mc_models[mkey] = {
                    "key": mkey,
                    "label": label,
                    "model": joblib.load(mdir / "model.joblib"),
                    "multipliers": np.asarray(metrics["val_multipliers"], dtype=np.float64),
                    "binary_threshold": float(metrics["derived_binary_benign_vs_attack"]["val_tuned"]["val_threshold"]),
                    "needs_float64": mkey == "logreg_10",
                }
                self.live_mc_specs.append((mkey, label))
            cand_file = tdir / ("cv_all_candidates.csv" if mkey == "xgb_10" else "val_candidates.csv")
            fi_file = tdir / "feature_importance_47features.csv"
            self.mc_details[mkey] = {
                "key": mkey,
                "label": label,
                "metrics": metrics,
                "report_tuned": _read_csv_records(tdir / "classification_report_test_tuned.csv"),
                "report_default": _read_csv_records(tdir / "classification_report_test_default.csv"),
                "cm_pct": _load_confusion_csv(tdir / "confusion_matrix_10x10_pct.csv"),
                "cm_counts": _load_confusion_csv(tdir / "confusion_matrix_10x10_counts.csv"),
                "candidates": _read_csv_records(cand_file, limit=25),
                "feature_importance": _read_csv_records(fi_file, limit=20) if fi_file.exists() else [],
            }
        self.live_mc_key_to_idx = {k: i for i, (k, _) in enumerate(self.live_mc_specs)}

        # 2. Load Stage 1 & 2 (15 Binary Detectors: 5 M2 XGB + 5 M1 RF NoSMOTE + 5 M1 RF SMOTE)
        self.bin_models: dict[str, dict[str, dict[str, Any]]] = {
            "m2_xgb": {},
            "m1_rf_nosmote": {},
            "m1_rf_smote": {},
        }
        px_dir = res_dir / "paper_xgb_paper_ratio" / "best_models"
        prf_dir = res_dir / "paper_rf" / "best_models"
        for atk in TARGET_ATTACKS:
            alow = atk.lower()
            # M2 XGBoost Paper-Ratio
            meta_x = json.loads((px_dir / f"paper_xgb_paper_ratio_{alow}_metadata.json").read_text(encoding="utf-8"))
            self.bin_models["m2_xgb"][atk] = {
                "attack": atk,
                "model": joblib.load(px_dir / f"paper_xgb_paper_ratio_{alow}_best_model.joblib"),
                "threshold": float(meta_x["best_threshold"]),
                "selected_indices": None,  # uses all 47
                "needs_float64": False,
                "k": 47,
            }
            # M1 RF Without & With SMOTE
            for cond, gkey in [("nosmote", "m1_rf_nosmote"), ("smote", "m1_rf_smote")]:
                meta_r = json.loads((prf_dir / f"paper_rf_{alow}_{cond}_metadata.json").read_text(encoding="utf-8"))
                self.bin_models[gkey][atk] = {
                    "attack": atk,
                    "model": joblib.load(prf_dir / f"paper_rf_{alow}_{cond}_best_model.joblib"),
                    "threshold": float(meta_r["metrics"]["val_threshold"]),
                    "selected_indices": np.asarray(meta_r["selected_indices"], dtype=np.int64),
                    "needs_float64": True,
                    "k": int(meta_r["best_k"]),
                }

        # 3. Load Benchmark & Scientific Evidence tables for Tab 1 (all 3 stages)
        self.overview_data = self._build_overview_payload(res_dir)

        # 4. Load compact demo samples & compact hash index
        self.samples: dict[str, pd.DataFrame] = {
            "mixed": pd.read_parquet(demo_dir / "demo_sample_1500.parquet"),
            "target5": pd.read_parquet(demo_dir / "demo_target5_1000.parquet"),
            "rare": pd.read_parquet(demo_dir / "demo_rare_600.parquet"),
        }
        self.sample_csv_files = {
            "mixed": demo_dir / "01_hon_hop_1500_co_nhan.csv",
            "no_label": demo_dir / "02_hon_hop_1500_khong_nhan.csv",
            "target5": demo_dir / "03_5_lop_muc_tieu_1000.csv",
            "rare": demo_dir / "04_lop_hiem_kho_600.csv",
        }
        npz = np.load(demo_dir / "heldout_hash_truth.npz")
        self.hash_keys = npz["hash_keys"]
        self.hash_labels = npz["hash_labels"]

        self._lock = threading.Lock()
        self.sim_cache: dict[str, dict[str, Any]] = {}
        self.sim_order: list[str] = []
        self.load_sec = round(time.perf_counter() - t0, 2)

    def _build_overview_payload(self, res_dir: Path) -> dict[str, Any]:
        # Build 3-model Stage 3 comparison summary from metrics.json
        s3_summary = []
        for mkey, label in MC_MODEL_SPECS:
            m = self.mc_details[mkey]["metrics"]
            td = m["test_summary_default"]
            tt = m["test_summary_tuned"]
            tm = m["timing"]
            db = m["derived_binary_benign_vs_attack"]["val_tuned"]
            s3_summary.append({
                "key": mkey,
                "model": label,
                "is_main": mkey == "xgb_10",
                "accuracy": round(float(tt["accuracy"]), 4),
                "default_macro_f1": round(float(td["macro_f1_10class"]), 4),
                "tuned_macro_f1": round(float(tt["macro_f1_10class"]), 4),
                "default_target5_f1": round(float(td["macro_f1_5targets"]), 4),
                "tuned_target5_f1": round(float(tt["macro_f1_5targets"]), 4),
                "weighted_f1": round(float(tt["weighted_f1_10class"]), 4),
                "ovr_pr_auc": round(float(tt["macro_ovr_pr_auc"]), 4),
                "benign_fpr_pct": round(float(tt["benign_fpr_pct"]), 4),
                "benign_fp": int(tt["benign_false_alarms"]),
                "binary_f1": round(float(db["f1"]), 4),
                "pred_ms": round(float(tm["test_predict_time_ms"]), 1),
                "throughput_fps": round(float(tm["test_throughput_flows_per_sec"]), 0),
                "size_kb": round(float(m["model_size_kb"]), 2),
            })

        # Per-class F1 across all 3 models
        xgb_cr = {r["Class"]: r for r in self.mc_details["xgb_10"]["report_tuned"]}
        rf_cr = {r["Class"]: r for r in self.mc_details["rf_10"]["report_tuned"]}
        lr_cr = {r["Class"]: r for r in self.mc_details["logreg_10"]["report_tuned"]}
        s3_per_class = []
        for cname in MULTICLASS_NAMES:
            s3_per_class.append({
                "Class": cname,
                "Target": bool(xgb_cr[cname]["Is_Paper_Target"]),
                "Support": int(xgb_cr[cname]["Support"]),
                "LogReg_F1": round(float(lr_cr[cname]["F1"]), 4),
                "RF_F1": round(float(rf_cr[cname]["F1"]), 4),
                "XGB_F1": round(float(xgb_cr[cname]["F1"]), 4),
                "Delta_XGB_RF": round(float(xgb_cr[cname]["F1"]) - float(rf_cr[cname]["F1"]), 4),
            })

        # Stage 1 tables
        s1_paper = _read_csv_records(res_dir / "comparison_3models" / "tables" / "table_comparison_paper_ratio_rf_vs_xgb.csv")
        s1_fair = _read_csv_records(res_dir / "paper_rf" / "tables" / "table_rf_fair_threshold_check.csv")
        s1_xgb = _read_csv_records(res_dir / "paper_xgb_paper_ratio" / "tables" / "summary_xgb_paper_ratio.csv")

        # Stage 2 tables
        s2_macro = _read_csv_records(res_dir / "mixed_stress_test" / "tables" / "table_mixed_macro_summary.csv")
        s2_detail = _read_csv_records(res_dir / "mixed_stress_test" / "tables" / "table_mixed_stress_test_m1_m2.csv")
        s2_or = _read_csv_records(res_dir / "mixed_stress_test" / "tables" / "table_or_ensemble_any_attack.csv")
        s2_far_xgb = _read_csv_records(res_dir / "mixed_stress_test" / "tables" / "matrix_cross_attack_far_xgb.csv")
        s2_far_rf = _read_csv_records(res_dir / "mixed_stress_test" / "tables" / "matrix_cross_attack_far_rf_nosmote.csv")

        # Stage 0 + Error Analysis
        ttl_summary = _read_csv_records(res_dir / "ttl_leakage_evidence" / "xgb_49features_with_ttl" / "tables" / "summary_xgb_paper_ratio.csv")
        ttl_iat = _read_csv_records(res_dir / "ttl_leakage_evidence" / "xgb_49features_with_ttl" / "tables" / "table_v3_iat_contribution.csv")
        ttl_top = _read_csv_records(res_dir / "ttl_leakage_evidence" / "xgb_49features_with_ttl" / "tables" / "table_xgb_top10_features.csv")
        # Build clean 5-row TTL dominance summary from top10 + summary
        ttl_rows = []
        ttl_summary_map = {r["Attack"]: r for r in ttl_summary}
        iat_map = {r["Attack"]: r for r in ttl_iat}
        for atk in TARGET_ATTACKS:
            rows_a = [r for r in ttl_top if r.get("attack", r.get("Attack")) == atk]
            min_g = next((float(r.get("gain_pct", r.get("Gain_Pct", 0.0))) for r in rows_a if r.get("feature", r.get("Feature")) == "MIN_TTL"), 0.0)
            max_g = next((float(r.get("gain_pct", r.get("Gain_Pct", 0.0))) for r in rows_a if r.get("feature", r.get("Feature")) == "MAX_TTL"), 0.0)
            sr = ttl_summary_map.get(atk, {})
            ir = iat_map.get(atk, {})
            ttl_rows.append({
                "Attack": atk,
                "MIN_TTL_Gain": round(min_g, 2),
                "MAX_TTL_Gain": round(max_g, 2),
                "Total_TTL_Gain": round(min_g + max_g, 2),
                "IAT_v3_Gain": round(float(ir.get("Total_v3_IAT_Gain_Pct", 0.0)), 2),
                "PaperRatio_F1_TTL": round(float(sr.get("Test_F1", 0.0)), 4),
                "FP_FN": f"{sr.get('Test_FP', 0)} / {sr.get('Test_FN', 0)}",
            })

        dedup_path = res_dir / "dedup_audit_by_class.csv"
        if not dedup_path.exists():
            dedup_path = res_dir.parent / "data" / "processed" / "dedup_audit_by_class.csv"

        err_dir = res_dir / "multiclass_xgb" / "error_analysis"
        xgb_tdir = res_dir / "multiclass_xgb" / "tables"
        return {
            "stage0": {
                "ttl_dominance": ttl_rows,
                "dedup_stats": _read_csv_records(dedup_path),
            },
            "stage1": {
                "paper_ratio": s1_paper,
                "fair_threshold": s1_fair,
                "xgb_summary": s1_xgb,
            },
            "stage2": {
                "macro_summary": s2_macro,
                "detail_15": s2_detail,
                "or_ensemble": s2_or,
                "far_xgb": s2_far_xgb,
                "far_rf": s2_far_rf,
            },
            "stage3": {
                "summary": s3_summary,
                "per_class": s3_per_class,
                "before_after": _read_csv_records(xgb_tdir / "table_comparison_mixed_478k_before_vs_after.csv"),
                "iat_v3": _read_csv_records(xgb_tdir / "table_v3_iat_multiclass_contribution.csv"),
                "upper_bound": _read_csv_records(err_dir / "table_test_upper_bound_vs_actual.csv"),
                "label_conflicts": _read_csv_records(err_dir / "table_label_conflicts_by_class.csv"),
                "top_confusions": _read_csv_records(err_dir / "table_top_confusions.csv", limit=20),
            },
            "figures": [
                {"key": k, "title": t, "stage": s}
                for k, t, s in FIGURE_CATALOG
                if k in self.allowed_figures
            ],
        }

    def lookup_dataset_labels(self, X_f32: np.ndarray) -> tuple[np.ndarray, int]:
        if len(self.hash_keys) == 0 or len(X_f32) == 0:
            return np.full(len(X_f32), -1, dtype=np.int8), 0
        X_df = pd.DataFrame({c: X_f32[:, i] for i, c in enumerate(self.feature_cols)})
        hq = pd.util.hash_pandas_object(X_df, index=False).to_numpy(dtype=np.uint64)
        pos = np.searchsorted(self.hash_keys, hq, side="left")
        safe_pos = np.minimum(pos, len(self.hash_keys) - 1)
        matched = (pos < len(self.hash_keys)) & (self.hash_keys[safe_pos] == hq)
        y_found = np.where(matched, self.hash_labels[safe_pos], -1).astype(np.int8)
        return y_found, int(np.sum(matched))

    def parse_and_clean_csv(self, raw_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
        if not raw_bytes:
            raise ValueError("Tệp CSV rỗng.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Tệp CSV vượt quá giới hạn {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

        first_line = raw_bytes[:4096].decode("utf-8-sig", errors="replace").splitlines()[0]
        sep = ";" if first_line.count(";") > first_line.count(",") else ","
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]

        if len(df) > MAX_UPLOAD_ROWS:
            raise ValueError(f"Tệp có {len(df):,} dòng, vượt giới hạn demo online ({MAX_UPLOAD_ROWS:,} dòng).")

        dropped_present = [c for c in df.columns if c in LEAKAGE_DROP_COLS]
        if dropped_present:
            df = df.drop(columns=dropped_present)

        missing_cols = [c for c in self.feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"CSV thiếu {len(missing_cols)} cột đặc trưng (ví dụ: {', '.join(missing_cols[:5])}). "
                f"Hỗ trợ CSV sạch 47 cột hoặc CSV thô 55 cột NF-UNSW-NB15-v3."
            )

        repaired_dur0 = 0
        if {"FLOW_DURATION_MILLISECONDS", "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "IN_BYTES", "OUT_BYTES"} <= set(df.columns):
            dur = pd.to_numeric(df["FLOW_DURATION_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.float64)
            s2d = pd.to_numeric(df["SRC_TO_DST_SECOND_BYTES"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            d2s = pd.to_numeric(df["DST_TO_SRC_SECOND_BYTES"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            dur0_mask = dur == 0
            repaired_dur0 = int(np.sum(dur0_mask))
            if repaired_dur0 > 0:
                out_b = pd.to_numeric(df["OUT_BYTES"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                in_b = pd.to_numeric(df["IN_BYTES"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                s2d[dur0_mask] = out_b[dur0_mask] / 1.0
                d2s[dur0_mask] = in_b[dur0_mask] / 1.0
                df["SRC_TO_DST_SECOND_BYTES"] = s2d
                df["DST_TO_SRC_SECOND_BYTES"] = d2s

        for col in self.feature_cols:
            s = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            df[col] = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        return df, {
            "raw_leakage_dropped": dropped_present,
            "repaired_dur0_rows": repaired_dur0,
            "delimiter": sep,
            "n_rows": int(len(df)),
        }

    def run_batch_simulation(self, df: pd.DataFrame, source_name: str, schema_info: dict[str, Any]) -> dict[str, Any]:
        n = int(len(df))
        if n == 0:
            raise ValueError("Tệp CSV không có dòng dữ liệu nào.")

        X_f32 = np.ascontiguousarray(df[self.feature_cols].to_numpy(dtype=np.float32))
        X_f64 = X_f32.astype(np.float64, copy=False)

        label_mode = "none"
        y_true: np.ndarray | None = None
        y_binary: np.ndarray | None = None
        true_names: list[str] | None = None

        if "Attack" in df.columns:
            raw_atk = df["Attack"].astype(str).str.strip().tolist()
            mapped = [ATTACK_NAME_LOWER_MAP.get(a.lower(), -1) for a in raw_atk]
            arr = np.asarray(mapped, dtype=np.int8)
            if np.any(arr >= 0):
                label_mode = "multiclass"
                y_true = arr
                y_binary = (arr > 0).astype(np.int8)
                true_names = [MULTICLASS_NAMES[i] if i >= 0 else raw_atk[k] for k, i in enumerate(mapped)]
        if label_mode == "none" and "Label" in df.columns:
            lbl = pd.to_numeric(df["Label"], errors="coerce").fillna(-1).to_numpy(dtype=np.int8)
            if np.any((lbl == 0) | (lbl == 1)):
                label_mode = "binary"
                y_binary = np.where(lbl > 0, 1, 0).astype(np.int8)
                true_names = ["Attack" if v == 1 else "Benign" for v in y_binary]

        # Run Stage 3 (loaded multiclass models)
        n_mc = len(self.live_mc_specs)
        mc_preds = np.empty((n_mc, n), dtype=np.int8)
        mc_probs = np.empty((n_mc, n), dtype=np.float32)
        mc_atk_probs = np.empty((n_mc, n), dtype=np.float32)
        mc_times_ms: dict[str, float] = {}

        t_all = time.perf_counter()
        row_idx = np.arange(n)
        for m_idx, (mkey, _) in enumerate(self.live_mc_specs):
            info = self.mc_models[mkey]
            x_in = X_f64 if info["needs_float64"] else X_f32
            t0 = time.perf_counter()
            proba = info["model"].predict_proba(x_in).astype(np.float64)
            mc_times_ms[mkey] = round((time.perf_counter() - t0) * 1000.0, 2)
            scores = proba * info["multipliers"][None, :]
            pred_ids = np.argmax(scores, axis=1).astype(np.int8)
            mc_preds[m_idx] = pred_ids
            mc_probs[m_idx] = proba[row_idx, pred_ids].astype(np.float32)
            mc_atk_probs[m_idx] = (1.0 - proba[:, 0]).astype(np.float32)

        # Run Stage 1 & 2 (15 binary detectors)
        bin_preds: dict[str, np.ndarray] = {}
        bin_probs: dict[str, np.ndarray] = {}
        bin_times_ms: dict[str, float] = {}
        for gkey, _glabel in BINARY_GROUPS:
            t_g = time.perf_counter()
            gp = np.empty((len(TARGET_ATTACKS), n), dtype=np.int8)
            gpr = np.empty((len(TARGET_ATTACKS), n), dtype=np.float32)
            for a_idx, atk in enumerate(TARGET_ATTACKS):
                binfo = self.bin_models[gkey][atk]
                x_b = X_f64 if binfo["needs_float64"] else X_f32
                if binfo["selected_indices"] is not None:
                    x_b = x_b[:, binfo["selected_indices"]]
                p1 = binfo["model"].predict_proba(x_b)[:, 1].astype(np.float32)
                gpr[a_idx] = p1
                gp[a_idx] = (p1 >= binfo["threshold"]).astype(np.int8)
            bin_preds[gkey] = gp
            bin_probs[gkey] = gpr
            bin_times_ms[gkey] = round((time.perf_counter() - t_g) * 1000.0, 2)

        total_infer_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

        fi = self.feat_index
        disagree_mask = np.any(mc_preds != mc_preds[0:1, :], axis=0)

        audit_y_true: np.ndarray | None = None
        audit_matched_count = 0
        audit_true_names: list[str] | None = None
        if label_mode == "none":
            audit_y_true, audit_matched_count = self.lookup_dataset_labels(X_f32)
            if audit_matched_count > 0:
                audit_true_names = [MULTICLASS_NAMES[int(i)] if i >= 0 else None for i in audit_y_true]

        sim_id = uuid.uuid4().hex[:12]
        entry = {
            "sim_id": sim_id,
            "source_name": source_name,
            "schema_info": schema_info,
            "n_rows": n,
            "label_mode": label_mode,
            "X_f32": X_f32,
            "y_true": y_true,
            "y_binary": y_binary,
            "true_names": true_names,
            "audit_y_true": audit_y_true,
            "audit_matched_count": audit_matched_count,
            "audit_true_names": audit_true_names,
            "mc_preds": mc_preds,
            "mc_probs": mc_probs,
            "mc_atk_probs": mc_atk_probs,
            "mc_times_ms": mc_times_ms,
            "bin_preds": bin_preds,
            "bin_probs": bin_probs,
            "bin_times_ms": bin_times_ms,
            "total_infer_ms": total_infer_ms,
            "disagree_mask": disagree_mask,
            "meta": {
                "proto": np.rint(X_f32[:, fi["PROTOCOL"]]).astype(np.int32),
                "src_port": np.rint(X_f32[:, fi["L4_SRC_PORT"]]).astype(np.int32),
                "dst_port": np.rint(X_f32[:, fi["L4_DST_PORT"]]).astype(np.int32),
                "dur_ms": X_f32[:, fi["FLOW_DURATION_MILLISECONDS"]],
                "in_bytes": X_f32[:, fi["IN_BYTES"]],
                "out_bytes": X_f32[:, fi["OUT_BYTES"]],
            },
        }

        with self._lock:
            self.sim_cache[sim_id] = entry
            self.sim_order.append(sim_id)
            while len(self.sim_order) > 3:
                old_id = self.sim_order.pop(0)
                self.sim_cache.pop(old_id, None)
            gc.collect()

        return {
            "sim_id": sim_id,
            "source_name": source_name,
            "n_rows": n,
            "label_mode": label_mode,
            "has_dataset_audit": audit_matched_count > 0,
            "audit_matched_count": audit_matched_count,
            "schema_info": schema_info,
            "total_infer_ms": total_infer_ms,
            "mc_times_ms": mc_times_ms,
            "bin_times_ms": bin_times_ms,
        }

    def get_sim_progress(
        self,
        sim_id: str,
        upto: int,
        focus_model: str = "xgb_10",
        binary_group: str = "m2_xgb",
        row_filter: str = "all",
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self.sim_cache.get(sim_id)
        if entry is None:
            raise KeyError("Phiên mô phỏng không tồn tại hoặc đã hết hạn. Vui lòng nạp lại.")

        n = entry["n_rows"]
        k = max(0, min(int(upto), n))
        finished = n > 0 and k >= n
        raw_label_mode = entry["label_mode"]
        mc_preds = entry["mc_preds"]
        mc_probs = entry["mc_probs"]
        meta = entry["meta"]

        audit_matched = int(entry.get("audit_matched_count", 0))
        using_dataset_audit = bool(finished and raw_label_mode == "none" and audit_matched > 0)
        if using_dataset_audit:
            eff_label_mode = "multiclass"
            eff_y_true = entry["audit_y_true"]
            eff_y_binary = np.where(eff_y_true >= 0, (eff_y_true > 0).astype(np.int8), -1)
            eff_true_names = entry["audit_true_names"]
            truth_source = "dataset_lookup"
        else:
            eff_label_mode = raw_label_mode
            eff_y_true = entry["y_true"]
            eff_y_binary = entry["y_binary"]
            eff_true_names = entry["true_names"]
            truth_source = "csv" if raw_label_mode != "none" else "none"

        if focus_model not in self.live_mc_key_to_idx:
            focus_model = "xgb_10"
        focus_idx = self.live_mc_key_to_idx[focus_model]
        if binary_group not in entry["bin_preds"]:
            binary_group = "m2_xgb"

        # 1. Multiclass stats (Stage 3)
        per_model_stats = []
        recent_start = max(0, k - 6)
        for m_idx, (mkey, mlabel) in enumerate(self.live_mc_specs):
            p_slice = mc_preds[m_idx, :k]
            n_alerts = int(np.sum(p_slice != 0)) if k > 0 else 0
            counts = np.bincount(p_slice, minlength=len(MULTICLASS_NAMES)) if k > 0 else np.zeros(len(MULTICLASS_NAMES), dtype=int)
            class_dist = [
                {"class_name": MULTICLASS_NAMES[c], "count": int(counts[c])}
                for c in range(len(MULTICLASS_NAMES))
                if counts[c] > 0 or c == 0
            ]

            eval_metrics: dict[str, Any] = {}
            cm_live = None
            if k > 0 and eff_label_mode == "multiclass" and eff_y_true is not None:
                valid = eff_y_true[:k] >= 0
                yt = eff_y_true[:k][valid]
                yp = p_slice[valid]
                if len(yt) > 0:
                    cm = np.bincount(yt.astype(np.int32) * 10 + yp.astype(np.int32), minlength=100).reshape(10, 10)
                    eval_metrics = _compute_mc_metrics(cm, yt, yp)
                    if mkey == focus_model:
                        cm_live = cm.tolist()
            elif k > 0 and eff_label_mode == "binary" and eff_y_binary is not None:
                valid = eff_y_binary[:k] >= 0
                yb = eff_y_binary[:k][valid]
                pb = (p_slice[valid] != 0).astype(np.int8)
                ben_m = yb == 0
                atk_m = yb == 1
                ben_tot = int(np.sum(ben_m))
                ben_fp = int(np.sum(pb[ben_m] == 1)) if ben_tot > 0 else 0
                atk_tot = int(np.sum(atk_m))
                atk_tp = int(np.sum(pb[atk_m] == 1)) if atk_tot > 0 else 0
                eval_metrics = {
                    "accuracy": round(float(np.mean(yb == pb)), 4) if len(yb) > 0 else None,
                    "macro_f1": None,
                    "target5_f1": None,
                    "benign_total": ben_tot,
                    "benign_fp": ben_fp,
                    "benign_fpr_pct": round(ben_fp / ben_tot * 100.0, 4) if ben_tot > 0 else None,
                    "attack_total": atk_tot,
                    "attack_caught": atk_tp,
                    "attack_recall_pct": round(atk_tp / atk_tot * 100.0, 2) if atk_tot > 0 else None,
                }

            mini_rows = []
            for r_i in range(k - 1, recent_start - 1, -1):
                pid = int(mc_preds[m_idx, r_i])
                tname = eff_true_names[r_i] if eff_true_names is not None else None
                status = "ok"
                if eff_label_mode == "multiclass" and eff_y_true is not None and eff_y_true[r_i] >= 0:
                    status = "exact" if pid == int(eff_y_true[r_i]) else ("fp" if int(eff_y_true[r_i]) == 0 and pid != 0 else "miss")
                mini_rows.append({
                    "idx": r_i + 1,
                    "pred": MULTICLASS_NAMES[pid],
                    "prob": round(float(mc_probs[m_idx, r_i]) * 100.0, 1),
                    "true": tname,
                    "status": status,
                })

            per_model_stats.append({
                "key": mkey,
                "label": mlabel,
                "is_main": mkey == "xgb_10",
                "n_processed": k,
                "n_alerts": n_alerts,
                "n_benign_pred": k - n_alerts,
                "alert_rate_pct": round(n_alerts / k * 100.0, 2) if k > 0 else 0.0,
                "batch_time_ms": entry["mc_times_ms"][mkey],
                "eval": eval_metrics,
                "class_dist": class_dist,
                "cm_live": cm_live if mkey == focus_model else None,
                "mini_rows": mini_rows,
            })

        # 2. Binary Stress Test live stats (Stage 1 & 2) for selected binary_group
        bp_mat = entry["bin_preds"][binary_group][:, :k]
        binary_stress = []
        total_cross_fp = 0
        mixed_f1_list = []
        for a_idx, atk in enumerate(TARGET_ATTACKS):
            pred_pos = bp_mat[a_idx] if k > 0 else np.empty(0, dtype=np.int8)
            n_pos_pred = int(np.sum(pred_pos == 1))
            row_s: dict[str, Any] = {
                "attack": atk,
                "threshold": round(self.bin_models[binary_group][atk]["threshold"], 3),
                "k_feats": int(self.bin_models[binary_group][atk]["k"]),
                "n_alerts": n_pos_pred,
                "support": None,
                "tp": None,
                "fp_benign": None,
                "fp_cross_attack": None,
                "precision": None,
                "recall": None,
                "mixed_f1": None,
            }
            if k > 0 and eff_label_mode == "multiclass" and eff_y_true is not None:
                yt = eff_y_true[:k]
                cid = MULTICLASS_TO_ID[atk]
                is_tgt = yt == cid
                is_ben = yt == 0
                is_other_atk = (yt > 0) & (~is_tgt)
                sup = int(np.sum(is_tgt))
                tp = int(np.sum((pred_pos == 1) & is_tgt))
                fp_ben = int(np.sum((pred_pos == 1) & is_ben))
                fp_cross = int(np.sum((pred_pos == 1) & is_other_atk))
                tot_fp = fp_ben + fp_cross
                fn = sup - tp
                prec = tp / (tp + tot_fp) if (tp + tot_fp) > 0 else 0.0
                rec = tp / sup if sup > 0 else None
                f1 = (2 * tp / (2 * tp + tot_fp + fn)) if (2 * tp + tot_fp + fn) > 0 else 0.0
                total_cross_fp += fp_cross
                if sup > 0:
                    mixed_f1_list.append(f1)
                row_s.update({
                    "support": sup,
                    "tp": tp,
                    "fp_benign": fp_ben,
                    "fp_cross_attack": fp_cross,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4) if rec is not None else None,
                    "mixed_f1": round(f1, 4),
                })
            binary_stress.append(row_s)

        # OR-Ensemble (Benign vs Any Attack) for selected binary_group
        or_pred = (np.any(bp_mat == 1, axis=0)).astype(np.int8) if k > 0 else np.empty(0, dtype=np.int8)
        or_stats: dict[str, Any] = {
            "group": binary_group,
            "n_alerts": int(np.sum(or_pred == 1)),
            "or_f1": None,
            "or_precision": None,
            "or_recall": None,
            "fp_benign": None,
            "fn_attack": None,
            "mixed_macro_f1": round(float(np.mean(mixed_f1_list)), 4) if mixed_f1_list else None,
            "total_cross_fp": total_cross_fp if eff_label_mode == "multiclass" else None,
        }
        if k > 0 and eff_y_binary is not None:
            valid = eff_y_binary[:k] >= 0
            yb = eff_y_binary[:k][valid]
            yp = or_pred[valid]
            tp_o = int(np.sum((yb == 1) & (yp == 1)))
            fp_o = int(np.sum((yb == 0) & (yp == 1)))
            fn_o = int(np.sum((yb == 1) & (yp == 0)))
            or_stats.update({
                "fp_benign": fp_o,
                "fn_attack": fn_o,
                "or_precision": round(tp_o / (tp_o + fp_o), 4) if (tp_o + fp_o) > 0 else 0.0,
                "or_recall": round(tp_o / (tp_o + fn_o), 4) if (tp_o + fn_o) > 0 else None,
                "or_f1": round(2 * tp_o / (2 * tp_o + fp_o + fn_o), 4) if (2 * tp_o + fp_o + fn_o) > 0 else None,
            })

        # Post-simulation audit
        post_audit = None
        if finished:
            if eff_label_mode == "none":
                post_audit = {"available": False, "n_rows": n}
            else:
                fstat = per_model_stats[focus_idx]
                fev = fstat["eval"]
                post_audit = {
                    "available": True,
                    "truth_source": truth_source,
                    "n_rows": n,
                    "matched_count": n if raw_label_mode != "none" else audit_matched,
                    "focus_label": fstat["label"],
                    "focus_accuracy": fev.get("accuracy"),
                    "focus_macro_f1": fev.get("macro_f1"),
                    "focus_target5_f1": fev.get("target5_f1"),
                    "focus_tp": int(fev.get("attack_caught", 0)),
                    "focus_fn": max(0, int(fev.get("attack_total", 0)) - int(fev.get("attack_caught", 0))),
                    "focus_fp": int(fev.get("benign_fp", 0)),
                    "focus_tn": max(0, int(fev.get("benign_total", 0)) - int(fev.get("benign_fp", 0))),
                    "true_attack_total": int(fev.get("attack_total", 0)),
                    "true_benign_total": int(fev.get("benign_total", 0)),
                    "focus_attack_recall_pct": fev.get("attack_recall_pct"),
                    "focus_benign_fpr_pct": fev.get("benign_fpr_pct"),
                }

        # Filter rows for table
        if k == 0:
            filtered_indices = np.empty(0, dtype=np.int64)
        else:
            if row_filter == "attacks":
                mask = np.any(mc_preds[:, :k] != 0, axis=0)
            elif row_filter == "focus_attacks":
                mask = mc_preds[focus_idx, :k] != 0
            elif row_filter == "disagree":
                mask = entry["disagree_mask"][:k]
            elif row_filter == "cross_alarm":
                # Rows where >= 2 binary detectors in selected group fire simultaneously!
                mask = np.sum(bp_mat, axis=0) >= 2
            elif row_filter == "focus_error" and eff_label_mode == "multiclass" and eff_y_true is not None:
                mask = (eff_y_true[:k] >= 0) & (mc_preds[focus_idx, :k] != eff_y_true[:k])
            elif row_filter == "fn_only" and eff_y_binary is not None:
                mask = (eff_y_binary[:k] == 1) & (mc_preds[focus_idx, :k] == 0)
            elif row_filter == "fp_only" and eff_y_binary is not None:
                mask = (eff_y_binary[:k] == 0) & (mc_preds[focus_idx, :k] != 0)
            else:
                mask = np.ones(k, dtype=bool)
            filtered_indices = np.flatnonzero(mask)[::-1]

        total_filtered = int(len(filtered_indices))
        page_size = max(10, min(int(page_size), 200))
        total_pages = max(1, (total_filtered + page_size - 1) // page_size)
        page = max(1, min(int(page), total_pages))
        start_pos = (page - 1) * page_size
        page_idx = filtered_indices[start_pos : start_pos + page_size]

        table_rows = []
        for r_i in page_idx.tolist():
            pcode = int(meta["proto"][r_i])
            row_preds = {}
            for m_idx, (mkey, _) in enumerate(self.live_mc_specs):
                pid = int(mc_preds[m_idx, r_i])
                row_preds[mkey] = {
                    "pred": MULTICLASS_NAMES[pid],
                    "prob": round(float(mc_probs[m_idx, r_i]) * 100.0, 1),
                }
            fired_detectors = [
                atk for a_idx, atk in enumerate(TARGET_ATTACKS) if int(bp_mat[a_idx, r_i]) == 1
            ]
            table_rows.append({
                "idx": r_i + 1,
                "proto": PROTO_MAP.get(pcode, str(pcode)),
                "src_port": int(meta["src_port"][r_i]),
                "dst_port": int(meta["dst_port"][r_i]),
                "dur_ms": round(float(meta["dur_ms"][r_i]), 1),
                "in_bytes": int(round(float(meta["in_bytes"][r_i]))),
                "out_bytes": int(round(float(meta["out_bytes"][r_i]))),
                "true_label": eff_true_names[r_i] if eff_true_names is not None else None,
                "preds": row_preds,
                "fired_detectors": fired_detectors,
            })

        return {
            "sim_id": sim_id,
            "source_name": entry["source_name"],
            "n_rows": n,
            "k": k,
            "finished": finished,
            "raw_label_mode": raw_label_mode,
            "has_dataset_audit": audit_matched > 0,
            "label_mode": eff_label_mode,
            "truth_source": truth_source,
            "focus_model": focus_model,
            "binary_group": binary_group,
            "post_audit": post_audit,
            "per_model": per_model_stats,
            "binary_stress": binary_stress,
            "or_ensemble": or_stats,
            "total_filtered": total_filtered,
            "page": page,
            "total_pages": total_pages,
            "rows": table_rows,
        }

    def inspect_sim_row(self, sim_id: str, row_num_1based: int, reveal: bool = False) -> dict[str, Any]:
        with self._lock:
            entry = self.sim_cache.get(sim_id)
        if entry is None:
            raise KeyError("Phiên mô phỏng không tồn tại.")
        idx = int(row_num_1based) - 1
        if idx < 0 or idx >= entry["n_rows"]:
            raise ValueError("Chỉ số dòng ngoài phạm vi.")

        x_f32 = entry["X_f32"][idx : idx + 1]
        x_f64 = x_f32.astype(np.float64, copy=False)

        # 3 Multiclass probabilities
        mc_probs_detail = []
        for m_idx, (mkey, mlabel) in enumerate(self.live_mc_specs):
            info = self.mc_models[mkey]
            x_in = x_f64 if info["needs_float64"] else x_f32
            proba = info["model"].predict_proba(x_in).astype(np.float64)[0]
            pred_id = int(entry["mc_preds"][m_idx, idx])
            top_ids = np.argsort(proba)[::-1][:4]
            mc_probs_detail.append({
                "key": mkey,
                "label": mlabel,
                "pred": MULTICLASS_NAMES[pred_id],
                "attack_prob": round((1.0 - float(proba[0])) * 100.0, 2),
                "top_probs": [
                    {"class_name": MULTICLASS_NAMES[int(cid)], "prob_pct": round(float(proba[cid]) * 100.0, 2)}
                    for cid in top_ids
                ],
            })

        # 15 Binary detector reactions on this exact flow
        bin_reactions = {}
        for gkey, glabel in BINARY_GROUPS:
            items = []
            for a_idx, atk in enumerate(TARGET_ATTACKS):
                th = self.bin_models[gkey][atk]["threshold"]
                prob = float(entry["bin_probs"][gkey][a_idx, idx])
                fired = bool(entry["bin_preds"][gkey][a_idx, idx] == 1)
                items.append({
                    "attack": atk,
                    "prob_pct": round(prob * 100.0, 2),
                    "threshold_pct": round(th * 100.0, 1),
                    "fired": fired,
                })
            bin_reactions[gkey] = {"label": glabel, "detectors": items}

        key_feats = [
            "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
            "FLOW_DURATION_MILLISECONDS", "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
            "TCP_FLAGS", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
            "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
            "SRC_TO_DST_IAT_AVG", "DST_TO_SRC_IAT_AVG",
        ]
        feat_vals = [
            {"name": fname, "value": round(float(x_f32[0, self.feat_index[fname]]), 4)}
            for fname in key_feats if fname in self.feat_index
        ]

        t_lbl = None
        if entry["true_names"] is not None:
            t_lbl = entry["true_names"][idx]
        elif reveal and entry.get("audit_true_names") is not None:
            t_lbl = entry["audit_true_names"][idx]

        return {
            "idx": row_num_1based,
            "true_label": t_lbl,
            "mc_models": mc_probs_detail,
            "bin_reactions": bin_reactions,
            "features": feat_vals,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NF-UNSW-NB15-v3 IDS | Đồ án IT3150 — Nguyễn Hải Nam</title>
<style>
  :root {
    --bg: #f5f6f8;
    --surface: #ffffff;
    --surface-alt: #f9fafb;
    --border: #dfe3e8;
    --border-strong: #c4ccd4;
    --text: #1b1f24;
    --text-sec: #57606a;
    --text-muted: #76808a;
    --primary: #1b4d89;
    --primary-soft: #eef4fc;
    --primary-border: #bfd4f2;
    --green: #166534;
    --green-bg: #eefaf2;
    --green-border: #bce3c9;
    --red: #b42318;
    --red-bg: #fef2f2;
    --red-border: #f3c1bd;
    --amber: #9a4a06;
    --amber-bg: #fff8eb;
    --amber-border: #f2d49b;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 13.5px; line-height: 1.48; }
  .mono { font-family: var(--mono); }
  .num { font-variant-numeric: tabular-nums; }

  .topbar { background: var(--surface); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 30; }
  .topbar-inner { max-width: 1480px; margin: 0 auto; padding: 0 24px; display: flex; align-items: center; justify-content: space-between; gap: 16px; min-height: 56px; flex-wrap: wrap; }
  .brand h1 { margin: 0; font-size: 15px; font-weight: 700; color: var(--primary); }
  .brand-sub { font-size: 11.5px; color: var(--text-sec); }
  .nav-tabs { display: flex; gap: 4px; align-items: flex-end; }
  .nav-tab { background: transparent; border: none; border-bottom: 2px solid transparent; padding: 14px 16px 12px; font-size: 13.5px; font-weight: 500; color: var(--text-sec); cursor: pointer; }
  .nav-tab:hover { color: var(--text); }
  .nav-tab.active { color: var(--primary); border-bottom-color: var(--primary); font-weight: 600; }
  .status-line { font-size: 12px; color: var(--text-sec); white-space: nowrap; }

  .wrap { max-width: 1480px; margin: 0 auto; padding: 18px 24px 40px; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section { margin-bottom: 18px; }
  .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 16px 18px; }
  .panel-header { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }
  .panel-title { margin: 0; font-size: 14.5px; font-weight: 600; color: var(--text); }
  .panel-note { font-size: 12px; color: var(--text-sec); }

  .meta-strip { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
  .meta-box { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 11px 14px; }
  .meta-box.main-box { border-color: var(--primary-border); background: var(--primary-soft); }
  .meta-label { font-size: 11.5px; color: var(--text-sec); margin-bottom: 3px; }
  .meta-val { font-size: 15px; font-weight: 600; }
  .meta-sub { font-size: 11.5px; color: var(--text-muted); margin-top: 2px; }

  .segmented { display: inline-flex; background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 2px; gap: 2px; flex-wrap: wrap; }
  .seg-btn { border: none; background: transparent; color: var(--text-sec); padding: 5px 11px; border-radius: 4px; font-size: 12.5px; font-weight: 500; cursor: pointer; }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active { background: var(--surface); color: var(--primary); box-shadow: 0 1px 2px rgba(0,0,0,0.08); font-weight: 600; }

  .btn { border: 1px solid var(--border-strong); background: var(--surface); color: var(--text); border-radius: 5px; padding: 6px 12px; font-size: 12.5px; font-weight: 500; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
  .btn:hover:not(:disabled) { background: var(--surface-alt); border-color: #9ba5b1; }
  .btn-primary { background: var(--primary); border-color: var(--primary); color: #fff; }
  .btn-primary:hover:not(:disabled) { background: #153e70; }
  select { border: 1px solid var(--border-strong); background: var(--surface); color: var(--text); border-radius: 5px; padding: 5px 9px; font-size: 12.5px; }

  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; background: #fff; }
  th, td { padding: 7px 10px; border: 1px solid #d0d7de; text-align: left; white-space: nowrap; background: #fff; }
  th { font-weight: 700; color: var(--text); font-size: 12px; }
  th.num-col, td.num-col { text-align: right; }
  tbody tr:hover td { background: #f8fafc; }
  tr.clickable { cursor: pointer; }
  tr.row-selected td { background: var(--primary-soft) !important; }

  .tag { display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 11px; font-weight: 600; border: 1px solid transparent; }
  .tag-main { background: var(--primary-soft); color: var(--primary); border-color: var(--primary-border); }
  .tag-safe { background: var(--green-bg); color: var(--green); border-color: var(--green-border); }
  .tag-atk { background: var(--red-bg); color: var(--red); border-color: var(--red-border); }
  .tag-warn { background: var(--amber-bg); color: var(--amber); border-color: var(--amber-border); }
  .tag-neutral { background: var(--surface-alt); color: var(--text-sec); border-color: var(--border); }

  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 1120px) { .meta-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } .grid-2, .grid-3 { grid-template-columns: 1fr; } }

  .cm-table th, .cm-table td { padding: 5px 6px; font-size: 11.5px; text-align: right; }
  .cm-table th:first-child, .cm-table td:first-child { text-align: left; font-weight: 600; position: sticky; left: 0; }

  .img-gallery { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 960px) { .img-gallery { grid-template-columns: 1fr; } }
  .img-card { border: 1px solid var(--border); border-radius: 5px; padding: 10px; background: var(--surface); }
  .img-card img { width: 100%; height: auto; display: block; border-radius: 3px; }

  .csv-toolbar { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 14px 18px; margin-bottom: 16px; }
  .csv-top-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; }
  .dropzone { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 8px 12px; border: 1px dashed var(--border-strong); border-radius: 5px; background: var(--surface-alt); }
  .dropzone.dragover { border-color: var(--primary); background: var(--primary-soft); }
  .csv-ctrl-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
  .progress-track { width: 200px; height: 7px; background: #e6e9ee; border-radius: 4px; overflow: hidden; }
  .progress-fill { height: 100%; background: var(--primary); width: 0%; transition: width 0.12s linear; }

  .model-pane { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }
  .model-pane.main-pane { border-color: var(--primary-border); box-shadow: inset 0 2px 0 var(--primary); }
  .pane-kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 4px; padding: 7px 8px; }
  .pk-label { font-size: 10.5px; color: var(--text-sec); }
  .pk-val { font-size: 13px; font-weight: 600; }
  .bar-bg { height: 6px; background: #e9ecf0; border-radius: 3px; overflow: hidden; }
  .bar-fg { height: 100%; background: var(--primary); }
  .error-banner { margin-top: 10px; padding: 8px 12px; background: var(--red-bg); border: 1px solid var(--red-border); color: var(--red); border-radius: 4px; font-size: 12.5px; display: none; }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <h1>NF-UNSW-NB15-v3 IDS — Thực nghiệm 3 Giai đoạn</h1>
      <div class="brand-sub">Học phần IT3150 | SV: Nguyễn Hải Nam (202416573) | GVHD: Nguyễn Thị Thu Giang</div>
    </div>
    <nav class="nav-tabs">
      <button class="nav-tab active" onclick="switchTab('results', this)">1. Báo cáo 3 Giai đoạn</button>
      <button class="nav-tab" onclick="switchTab('csv', this)">2. Mô phỏng Live &amp; Stress Test CSV</button>
    </nav>
    <div class="status-line" id="statusBadge">Đang tải mô hình...</div>
  </div>
</header>

<main class="wrap">
  <!-- ===================== TAB 1: 3-STAGE BENCHMARK ===================== -->
  <section id="tab-results" class="tab-pane active">
    <div class="meta-strip">
      <div class="meta-box">
        <div class="meta-label">Làm sạch &amp; Khử trùng lặp</div>
        <div class="meta-val num">2,365,424 &rarr; 2,139,422</div>
        <div class="meta-sub">47 đặc trưng hành vi (bỏ IP, Time, TTL)</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Phần 1 — Paper-Ratio (M1 vs M2)</div>
        <div class="meta-val num">F1 = 0.9961–0.9998</div>
        <div class="meta-sub">FineGrid 478k lọc lớp: RF 0.971 vs XGB 0.970</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Phần 2 — Stress Test Hỗn hợp 478k</div>
        <div class="meta-val num" style="color:var(--red);">Mixed F1 = 0.200</div>
        <div class="meta-sub">Cảnh báo chéo 60.4%–100% (105k+ FP chéo)</div>
      </div>
      <div class="meta-box main-box">
        <div class="meta-label">Phần 3 — M3 XGBoost (10 lớp)</div>
        <div class="meta-val num" style="color:var(--primary);">Macro F1 = 0.6702</div>
        <div class="meta-sub">5-Target = 0.5534 | Binary F1 = 0.9995</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Đánh đổi vận hành 10 lớp</div>
        <div class="meta-val num">18 FP | 9.4 MB</div>
        <div class="meta-sub">XGBoost gọn hơn RF ~7×, ít hơn 53.8% FP</div>
      </div>
    </div>

    <div class="section panel" style="padding:10px 14px;">
      <div class="panel-header" style="margin-bottom:0;">
        <span style="font-size:13px;font-weight:600;">Chọn giai đoạn xem kết quả:</span>
        <div class="segmented" id="stageTabs">
          <button class="seg-btn active" onclick="switchStage('stage0', this)">0. Dữ liệu &amp; Rò rỉ TTL</button>
          <button class="seg-btn" onclick="switchStage('stage1', this)">1. Phần 1: M1 RF vs M2 XGB (Nhị phân)</button>
          <button class="seg-btn" onclick="switchStage('stage2', this)">2. Phần 2: Stress Test Hỗn hợp 478k</button>
          <button class="seg-btn" onclick="switchStage('stage3', this)">3. Phần 3: M3 Đa lớp 10 lớp &amp; Phân tích lỗi</button>
        </div>
      </div>
    </div>

    <!-- STAGE 0 -->
    <div id="pane-stage0" class="stage-pane">
      <div class="section panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Kiểm toán rò rỉ đường tắt TTL (49 đặc trưng có TTL vs 47 đặc trưng sạch)</h2>
            <div class="panel-note">98.54% luồng Benign có MIN_TTL = 31 trong khi 99.85% Attack có MIN_TTL ∈ {62, 254, 255}, tạo trần giả tạo F1 ≈ 1.000 và triệt tiêu 8 cột IAT v3.</div>
          </div>
        </div>
        <div class="table-wrap" id="tblTtlDom"></div>
      </div>

      <div class="section panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Thống kê khử trùng lặp và phân chia tập sạch Full-Dedup (2,139,422 luồng × 47 đặc trưng)</h2>
            <div class="panel-note">Chia phân tầng theo nhóm hash vector 47 chiều (68.05% Train / 9.59% Val / 22.37% Held-out Test), bảo đảm 0% trùng lặp giao nhau.</div>
          </div>
        </div>
        <div class="table-wrap" id="tblDedup"></div>
      </div>

      <div class="section img-gallery" id="gal-stage0"></div>
    </div>

    <!-- STAGE 1 -->
    <div id="pane-stage1" class="stage-pane" style="display:none;">
      <div class="section panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Phần 1a: Đối chứng M1 (Random Forest 70 lượt chạy) vs M2 (XGBoost nhị phân) trên Paper-Ratio Test</h2>
            <div class="panel-note">Khi lọc riêng 1 họ tấn công với Benign theo đúng quy trình [1], cả RF và XGBoost đều đạt F1 = 0.9961–0.9998.</div>
          </div>
        </div>
        <div class="table-wrap" id="tblS1Paper"></div>
      </div>

      <div class="section panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Phần 1b: Kiểm tra công bằng độ mịn lưới ngưỡng trên Full-478k lọc lớp (PaperGrid vs FineGrid)</h2>
            <div class="panel-note">Đưa RF lên cùng lưới mịn FineGrid (0.005–0.995) giúp Analysis tăng 0.9179 &rarr; 0.9479 và DoS tăng 0.9291 &rarr; 0.9403 (Macro F1 = 0.9713 vs 0.9696 của XGB).</div>
          </div>
        </div>
        <div class="table-wrap" id="tblS1Fair"></div>
      </div>

      <div class="section img-gallery" id="gal-stage1"></div>
    </div>

    <!-- STAGE 2 -->
    <div id="pane-stage2" class="stage-pane" style="display:none;">
      <div class="section grid-2">
        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Phần 2a: Sụp đổ Macro F1 từ Lọc lớp sang Hỗn hợp 478,513 luồng</h2>
              <div class="panel-note">Macro F1 rơi từ 0.96–0.97 xuống 0.200 dù OR-Ensemble (Benign vs Any Attack) đạt 0.9955–0.9960.</div>
            </div>
          </div>
          <div class="table-wrap" id="tblS2Macro" style="margin-bottom:12px;"></div>
          <div class="table-wrap" id="tblS2Or"></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Phần 2b: Ma trận tỷ lệ cảnh báo chéo (%) — M2 XGBoost Paper-Ratio</h2>
              <div class="panel-note">Mỗi bộ dò nhị phân chỉ học ranh giới "Khác Benign" nên báo nhầm chéo 60.4%–100% sang 8 họ tấn công khác.</div>
            </div>
          </div>
          <div class="table-wrap" id="tblS2Far"></div>
        </div>
      </div>

      <div class="section panel">
        <div class="panel-header">
          <h2 class="panel-title">Chi tiết 15 bộ dò nhị phân trên tập hỗn hợp 478,513 luồng (Filtered vs Mixed)</h2>
        </div>
        <div class="table-wrap" id="tblS2Detail"></div>
      </div>

      <div class="section img-gallery" id="gal-stage2"></div>
    </div>

    <!-- STAGE 3 -->
    <div id="pane-stage3" class="stage-pane" style="display:none;">
      <div class="section panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Phần 3a: Đối chứng trực tiếp 3 mô hình 10 lớp trên 478,513 luồng Held-out Test</h2>
            <div class="panel-note">Chọn bất kỳ hàng nào để nạp Ma trận nhầm lẫn, Classification Report và Top đặc trưng bên dưới.</div>
          </div>
        </div>
        <div class="table-wrap" id="tblS3Summary"></div>
      </div>

      <div class="section grid-2">
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">F1 từng lớp của 3 mô hình 10 lớp (Val-Tuned)</h2>
          </div>
          <div class="table-wrap" id="tblS3PerClass"></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Cải thiện 5 lớp mục tiêu trước vs sau khi đa lớp hóa</h2>
          </div>
          <div class="table-wrap" id="tblS3BeforeAfter" style="margin-bottom:14px;"></div>
          <div style="font-size:13px;font-weight:600;margin-bottom:6px;">Đóng góp 8 đặc trưng IAT mới của v3 trong M3 (0.93% Gain)</div>
          <div class="table-wrap" id="tblS3Iat"></div>
        </div>
      </div>

      <!-- Interactive 10-class inspector -->
      <div class="section panel" id="modelInspectorPanel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Soi chi tiết mô hình 10 lớp (Ma trận nhầm lẫn, Classification Report, Lịch sử CV/Val)</h2>
            <div class="panel-note" id="inspectorMetaNote">Đang nạp...</div>
          </div>
          <div class="segmented" id="inspectorModelSeg"></div>
        </div>
        <div class="grid-2" style="margin-bottom:14px;">
          <div style="border:1px solid var(--border);border-radius:5px;padding:10px;">
            <div class="panel-header" style="margin-bottom:8px;">
              <strong style="font-size:12.5px;">Ma trận nhầm lẫn 10&times;10 (Tuned)</strong>
              <div class="segmented">
                <button class="seg-btn active" onclick="setCmMode('pct', this)">% hàng thật</button>
                <button class="seg-btn" onclick="setCmMode('counts', this)">Số luồng</button>
              </div>
            </div>
            <div class="table-wrap" id="inspectorCmWrap"></div>
          </div>
          <div style="border:1px solid var(--border);border-radius:5px;padding:10px;">
            <div class="panel-header" style="margin-bottom:8px;">
              <strong style="font-size:12.5px;">Classification Report 10 lớp</strong>
              <div class="segmented">
                <button class="seg-btn active" onclick="setCrMode('tuned', this)">Val-Tuned</button>
                <button class="seg-btn" onclick="setCrMode('default', this)">Default argmax</button>
              </div>
            </div>
            <div class="table-wrap" id="inspectorCrWrap"></div>
          </div>
        </div>
        <div class="grid-2">
          <div style="border:1px solid var(--border);border-radius:5px;padding:10px;">
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;" id="inspectorCandTitle">Lịch sử tìm kiếm cấu hình</div>
            <div class="table-wrap" style="max-height:260px;" id="inspectorCandWrap"></div>
          </div>
          <div style="border:1px solid var(--border);border-radius:5px;padding:10px;">
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Siêu tham số tối ưu &amp; Top đặc trưng</div>
            <div id="inspectorExtraWrap"></div>
          </div>
        </div>
      </div>

      <!-- Error analysis -->
      <div class="section panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Phân tích lỗi: Cận trên Recall từ xung đột vector 47 chiều &amp; Top cặp nhầm lẫn</h2>
            <div class="panel-note">Xung đột trùng khớp vector chỉ chiếm 0.06% toàn tập; sai số ở DoS, Backdoor, Analysis chủ yếu do vùng đặc trưng liên tục chồng lấn quanh Exploits và Fuzzers.</div>
          </div>
        </div>
        <div class="grid-2">
          <div class="table-wrap" id="tblS3Upper"></div>
          <div class="table-wrap" id="tblS3Confusions"></div>
        </div>
      </div>

      <div class="section img-gallery" id="gal-stage3"></div>
    </div>
  </section>

  <!-- ===================== TAB 2: LIVE SIMULATION & STRESS TEST ===================== -->
  <section id="tab-csv" class="tab-pane">
    <div class="csv-toolbar">
      <div class="csv-top-row">
        <div class="dropzone" id="csvDropzone">
          <input type="file" id="csvFileInput" accept=".csv,.txt" style="display:none;" onchange="handleFilePicked(this.files[0])" />
          <button class="btn btn-primary" onclick="document.getElementById('csvFileInput').click()">Tải CSV lên (47 hoặc 55 cột)</button>
          <span style="font-size:12px;color:var(--text-sec);">hoặc kéo thả <span class="mono">.csv</span> (chạy đồng thời tất cả 18 mô hình)</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <button class="btn btn-primary" onclick="loadSampleSimulation('mixed')">Mẫu hỗn hợp 10 lớp (1,500)</button>
          <button class="btn" onclick="loadSampleSimulation('target5')">Mẫu 5 lớp mục tiêu (1,000)</button>
          <button class="btn" onclick="loadSampleSimulation('rare')">Mẫu lớp hiếm/khó (600)</button>
          <select id="dlSampleSelect" onchange="if(this.value){downloadSampleCsv(this.value);this.value='';}">
            <option value="">Tải file CSV mẫu...</option>
            <option value="mixed">01_hon_hop_1500_co_nhan.csv</option>
            <option value="no_label">02_hon_hop_1500_khong_nhan.csv</option>
            <option value="target5">03_5_lop_muc_tieu_1000.csv</option>
            <option value="rare">04_lop_hiem_kho_600.csv</option>
          </select>
        </div>
      </div>

      <div id="csvErrorBanner" class="error-banner"></div>

      <div class="csv-ctrl-row" id="simControlRow" style="display:none;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary" id="btnSimPlay" onclick="toggleSimPlay()">Phát mô phỏng</button>
          <button class="btn" onclick="stepSimulation()">+1 bước</button>
          <button class="btn" onclick="finishSimulation()">Chạy hết ngay</button>
          <button class="btn" onclick="resetSimulation()">Đặt lại</button>
          <label style="font-size:12px;color:var(--text-sec);">Tốc độ:
            <select id="simBatchSize">
              <option value="25">25 dòng/bước</option>
              <option value="100" selected>100 dòng/bước</option>
              <option value="300">300 dòng/bước</option>
              <option value="1000">1,000 dòng/bước</option>
            </select>
          </label>
        </div>

        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:6px;">
            <div class="progress-track"><div class="progress-fill" id="simProgressFill"></div></div>
            <span class="mono num" style="font-size:12px;" id="simProgressText">0 / 0</span>
          </div>
          <div class="segmented">
            <button class="seg-btn active" id="viewSingleBtn" onclick="setSimViewMode('single', this)">1 mô hình 10 lớp</button>
            <button class="seg-btn" id="viewSplitBtn" onclick="setSimViewMode('split', this)">So sánh mô hình 10 lớp</button>
            <button class="seg-btn" id="viewStressBtn" onclick="setSimViewMode('stress', this)">Stress Test 15 bộ dò nhị phân (M1/M2)</button>
          </div>
        </div>
      </div>

      <div id="simFileSummaryLine" style="margin-top:8px;font-size:12px;color:var(--text-sec);display:none;"></div>
    </div>

    <div id="simEmptyState" class="panel" style="padding:36px 24px;text-align:center;">
      <div style="font-size:15px;font-weight:600;margin-bottom:6px;">Chọn tập mẫu hoặc tải CSV lên để chạy thử cả 3 giai đoạn trực tiếp</div>
      <div style="font-size:13px;color:var(--text-sec);max-width:720px;margin:0 auto;">
        Mỗi lượt chạy đều thực thi đồng thời <strong>3 mô hình 10 lớp</strong> (M3 XGBoost, RF 10 lớp, LogReg) và <strong>15 bộ dò nhị phân Paper-Ratio</strong> (5 M2 XGBoost, 5 M1 RF Without SMOTE, 5 M1 RF With SMOTE) để kiểm chứng trực tiếp hiện tượng cảnh báo chéo trên lưu lượng hỗn hợp.
      </div>
    </div>

    <div id="postSimAuditBox" class="panel" style="display:none;margin-bottom:14px;border-color:var(--primary-border);"></div>

    <!-- VIEW 1: SINGLE 10-CLASS MODEL -->
    <div id="simSingleView" style="display:none;">
      <div class="panel" style="margin-bottom:14px;">
        <div class="panel-header" style="margin-bottom:10px;">
          <div style="display:flex;align-items:center;gap:10px;">
            <h2 class="panel-title" id="singleModelTitle">M3 XGBoost (10 lớp)</h2>
            <span class="tag tag-main" id="singleModelBadge">Mô hình chính</span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <div class="segmented" id="singleModelSeg">
              <button class="seg-btn active" data-mkey="xgb_10" onclick="changeFocusModel('xgb_10')">M3 XGBoost (10 lớp)</button>
              <button class="seg-btn" data-mkey="rf_10" onclick="changeFocusModel('rf_10')">Random Forest (10 lớp)</button>
              <button class="seg-btn" data-mkey="logreg_10" onclick="changeFocusModel('logreg_10')">Logistic Regression (10 lớp)</button>
            </div>
            <select id="singleModelSelect" onchange="changeFocusModel(this.value)" style="display:none;">
              <option value="xgb_10" selected>M3 XGBoost (10 lớp)</option>
              <option value="rf_10">Random Forest (10 lớp)</option>
              <option value="logreg_10">Logistic Regression (10 lớp)</option>
            </select>
          </div>
        </div>
        <div class="meta-strip" style="margin-bottom:0;" id="singleKpiStrip"></div>
      </div>

      <div class="grid-2" style="margin-bottom:14px;">
        <div class="panel">
          <div class="panel-header" style="margin-bottom:8px;"><h3 class="panel-title" style="font-size:13.5px;">Phân bố lớp dự đoán</h3></div>
          <div id="singleClassDist"></div>
          <div id="singleLiveCmBox" style="margin-top:14px;display:none;">
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Ma trận nhầm lẫn trực tiếp</div>
            <div class="table-wrap" id="singleLiveCmWrap"></div>
          </div>
        </div>
        <div class="panel">
          <div class="panel-header" style="margin-bottom:8px;">
            <div>
              <h3 class="panel-title" style="font-size:13.5px;">Nhật ký dự đoán từng luồng</h3>
              <div class="panel-note">Bấm vào một dòng để xem xác suất 10 lớp + phản ứng 15 bộ dò nhị phân M1/M2.</div>
            </div>
            <select id="singleRowFilter" onchange="setRowFilter(this.value)">
              <option value="all">Tất cả luồng</option>
              <option value="focus_attacks">Chỉ luồng đoán tấn công</option>
              <option value="cross_alarm">Luồng có &ge;2 bộ dò nhị phân báo chéo</option>
              <option value="fn_only">Bỏ sót tấn công (FN)</option>
              <option value="fp_only">Báo giả Benign (FP)</option>
              <option value="focus_error">Đoán lệch nhãn 10 lớp</option>
            </select>
          </div>
          <div class="table-wrap" style="max-height:380px;">
            <table>
              <thead><tr><th>Dòng</th><th>Giao thức / Cổng</th><th class="num-col">Duration</th><th>Nhãn thật</th><th>Dự đoán (10 lớp)</th><th>Bộ dò M2 báo chéo</th></tr></thead>
              <tbody id="singleFlowBody"></tbody>
            </table>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:12px;">
            <span id="singlePageInfo"></span>
            <div style="display:flex;gap:6px;"><button class="btn" onclick="changePage(-1)">Trước</button><button class="btn" onclick="changePage(1)">Sau</button></div>
          </div>
        </div>
      </div>

      <div class="panel" id="singleRowInspector" style="display:none;"></div>
    </div>

    <!-- VIEW 2: SPLIT 3 MULTICLASS MODELS -->
    <div id="simSplitView" style="display:none;">
      <div class="grid-3" id="splitGrid3" style="margin-bottom:14px;"></div>
      <div class="panel">
        <div class="panel-header" style="margin-bottom:8px;">
          <div>
            <h2 class="panel-title">Đối chiếu 3 mô hình 10 lớp theo từng luồng</h2>
            <div class="panel-note">Bấm vào dòng bất kỳ để soi chi tiết bên dưới.</div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;">
            <select id="splitRowFilter" onchange="setRowFilter(this.value)">
              <option value="all">Tất cả luồng</option>
              <option value="disagree">Các luồng 3 mô hình bất đồng</option>
              <option value="attacks">Có ít nhất 1 mô hình báo tấn công</option>
            </select>
            <button class="btn" onclick="changePage(-1)">Trước</button>
            <span class="mono" style="font-size:12px;" id="splitPageInfo"></span>
            <button class="btn" onclick="changePage(1)">Sau</button>
          </div>
        </div>
        <div class="table-wrap" style="max-height:400px;">
          <table>
            <thead id="splitFlowHead"><tr><th>#</th><th>Luồng mạng</th><th>Nhãn thật</th><th>M3 XGBoost (Chính)</th><th>Logistic Regression</th></tr></thead>
            <tbody id="splitFlowBody"></tbody>
          </table>
        </div>
      </div>
      <div class="panel" id="splitRowInspector" style="margin-top:14px;display:none;"></div>
    </div>

    <!-- VIEW 3: LIVE BINARY STRESS TEST (M1 & M2) -->
    <div id="simStressView" style="display:none;">
      <div class="panel" style="margin-bottom:14px;">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Stress Test trực tiếp: 5 bộ dò nhị phân tách lớp (Paper-Ratio) trên dữ liệu đang chạy</h2>
            <div class="panel-note">Cho thấy trực tiếp vì sao mỗi bộ dò báo đúng Benign nhưng lại phát sinh cảnh báo chéo hàng loạt sang 8 họ tấn công khác.</div>
          </div>
          <div class="segmented" id="binaryGroupSeg">
            <button class="seg-btn active" onclick="changeBinaryGroup('m2_xgb', this)">M2 XGBoost (Paper-Ratio)</button>
            <button class="seg-btn" onclick="changeBinaryGroup('m1_rf_nosmote', this)">M1 RF (Without SMOTE)</button>
            <button class="seg-btn" onclick="changeBinaryGroup('m1_rf_smote', this)">M1 RF (With SMOTE)</button>
          </div>
        </div>
        <div class="meta-strip" id="stressKpiStrip" style="margin-bottom:12px;"></div>
        <div class="table-wrap" id="stressTableWrap"></div>
      </div>
    </div>
  </section>
</main>

<script>
const APP = {
  overview: null,
  detailsCache: {},
  inspectorKey: 'xgb_10',
  cmMode: 'pct',
  crMode: 'tuned',
  sim: { simId: null, nRows: 0, k: 0, timer: null, viewMode: 'single', focusModel: 'xgb_10', binaryGroup: 'm2_xgb', filter: 'all', page: 1, totalPages: 1, lastData: null },
};
const MC_LABELS_SHORT = ['Benign','Exploits','Fuzzers','Recon','Generic','DoS','Backdoor','Shellcode','Analysis','Worms'];
const esc = s => (s === null || s === undefined) ? '' : String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const fmt = (v, d=4) => (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : Number(v).toFixed(d);

function switchTab(name, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

function switchStage(st, btn) {
  document.querySelectorAll('.stage-pane').forEach(p => p.style.display = 'none');
  document.querySelectorAll('#stageTabs .seg-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('pane-' + st).style.display = 'block';
  btn.classList.add('active');
}

async function initApp() {
  try {
    const res = await fetch('/api/overview');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    APP.overview = await res.json();
    const nLive = 15 + (APP.overview.live_mc_models?.length || 2);
    const rfNote = APP.overview.load_rf_10 ? '18 mô hình' : `${nLive} mô hình live (chế độ 512MB)`;
    document.getElementById('statusBadge').textContent = `${rfNote} sẵn sàng (${APP.overview.load_sec}s)`;

    const liveMc = APP.overview.live_mc_models || APP.overview.mc_models;
    const sel = document.getElementById('singleModelSelect');
    sel.innerHTML = liveMc.map(m => `<option value="${m.key}">${esc(m.label)}</option>`).join('');
    document.getElementById('singleModelSeg').innerHTML = liveMc.map(m =>
      `<button class="seg-btn ${m.key === APP.sim.focusModel ? 'active' : ''}" data-mkey="${m.key}" onclick="changeFocusModel('${m.key}')">${esc(m.label)}</button>`
    ).join('') + (APP.overview.load_rf_10 ? '' : `<span class="tag tag-neutral" title="RF 10 lớp (~600MB RAM) xem ở Tab 1">RF 10 lớp: xem Tab 1</span>`);

    renderSimpleTable('tblTtlDom', APP.overview.stage0.ttl_dominance);
    renderSimpleTable('tblDedup', APP.overview.stage0.dedup_stats);
    renderSimpleTable('tblS1Paper', APP.overview.stage1.paper_ratio);
    renderSimpleTable('tblS1Fair', APP.overview.stage1.fair_threshold);
    renderSimpleTable('tblS2Macro', APP.overview.stage2.macro_summary);
    renderSimpleTable('tblS2Or', APP.overview.stage2.or_ensemble);
    renderSimpleTable('tblS2Far', APP.overview.stage2.far_xgb);
    renderSimpleTable('tblS2Detail', APP.overview.stage2.detail_15);

    renderStage3Tables();
    renderInspectorSelector();
    await selectInspectorModel('xgb_10');
    renderFigures();
    setupDropzone();
  } catch (err) {
    document.getElementById('statusBadge').textContent = 'Đang kết nối lại...';
    setTimeout(initApp, 1000);
  }
}

function renderSimpleTable(elId, rows) {
  const el = document.getElementById(elId);
  if (!rows || !rows.length) { el.innerHTML = '<div class="panel-note">Không có dữ liệu.</div>'; return; }
  const cols = Object.keys(rows[0]);
  el.innerHTML = `<table><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${
    rows.map(r => `<tr>${cols.map(c => {
      const v = r[c];
      if (typeof v === 'number' && !Number.isInteger(v)) return `<td class="num-col">${v.toFixed(4)}</td>`;
      if (typeof v === 'number') return `<td class="num-col">${v.toLocaleString()}</td>`;
      return `<td>${esc(v ?? '—')}</td>`;
    }).join('')}</tr>`).join('')
  }</tbody></table>`;
}

function renderStage3Tables() {
  const s3 = APP.overview.stage3;
  document.getElementById('tblS3Summary').innerHTML = `<table>
    <thead><tr><th>Mô hình</th><th class="num-col">Accuracy</th><th class="num-col">Macro F1 (Def &rarr; Tuned)</th><th class="num-col">5-Target F1</th><th class="num-col">OvR PR-AUC</th><th class="num-col">Benign FPR (FP)</th><th class="num-col">Binary F1</th><th class="num-col">Suy luận 478k</th><th class="num-col">Dung lượng</th></tr></thead>
    <tbody>${s3.summary.map(r => `<tr class="clickable ${r.key === APP.inspectorKey ? 'row-selected' : ''}" onclick="selectInspectorModel('${r.key}')">
      <td><strong>${esc(r.model)}</strong> ${r.is_main ? '<span class="tag tag-main">Chính</span>' : ''}</td>
      <td class="num-col">${fmt(r.accuracy)}</td>
      <td class="num-col">${fmt(r.default_macro_f1)} &rarr; <strong>${fmt(r.tuned_macro_f1)}</strong></td>
      <td class="num-col">${fmt(r.default_target5_f1)} &rarr; <strong>${fmt(r.tuned_target5_f1)}</strong></td>
      <td class="num-col">${fmt(r.ovr_pr_auc)}</td>
      <td class="num-col">${fmt(r.benign_fpr_pct)}% (${r.benign_fp.toLocaleString()})</td>
      <td class="num-col">${fmt(r.binary_f1)}</td>
      <td class="num-col">${r.pred_ms.toFixed(1)} ms (${Math.round(r.throughput_fps/1000)}k/s)</td>
      <td class="num-col">${r.size_kb.toLocaleString()} KB</td>
    </tr>`).join('')}</tbody></table>`;

  document.getElementById('tblS3PerClass').innerHTML = `<table>
    <thead><tr><th>Lớp</th><th class="num-col">Support</th><th class="num-col">LogReg</th><th class="num-col">RF 10 lớp</th><th class="num-col">M3 XGBoost</th><th class="num-col">&Delta; (XGB−RF)</th></tr></thead>
    <tbody>${s3.per_class.map(r => `<tr>
      <td><strong>${esc(r.Class)}</strong> ${r.Target ? '<span class="tag tag-neutral">5-Target</span>' : ''}</td>
      <td class="num-col">${r.Support.toLocaleString()}</td>
      <td class="num-col">${fmt(r.LogReg_F1)}</td>
      <td class="num-col">${fmt(r.RF_F1)}</td>
      <td class="num-col"><strong>${fmt(r.XGB_F1)}</strong></td>
      <td class="num-col" style="color:${r.Delta_XGB_RF >= 0 ? 'var(--green)' : 'var(--red)'};">${r.Delta_XGB_RF >= 0 ? '+' : ''}${fmt(r.Delta_XGB_RF)}</td>
    </tr>`).join('')}</tbody></table>`;

  renderSimpleTable('tblS3BeforeAfter', s3.before_after);
  renderSimpleTable('tblS3Iat', s3.iat_v3);
  renderSimpleTable('tblS3Upper', s3.upper_bound);
  renderSimpleTable('tblS3Confusions', s3.top_confusions);
}

function renderFigures() {
  const figs = APP.overview.figures || [];
  ['stage0', 'stage1', 'stage2', 'stage3'].forEach(st => {
    const sub = figs.filter(f => f.stage === st);
    document.getElementById('gal-' + st).innerHTML = sub.map(f =>
      `<div class="img-card"><div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">${esc(f.title)}</div><img src="/assets/${encodeURIComponent(f.key)}" alt="${esc(f.title)}" loading="lazy" /></div>`
    ).join('');
  });
}

function renderInspectorSelector() {
  document.getElementById('inspectorModelSeg').innerHTML = APP.overview.mc_models.map(m =>
    `<button class="seg-btn ${m.key === APP.inspectorKey ? 'active' : ''}" data-mkey="${m.key}" onclick="selectInspectorModel('${m.key}')">${esc(m.label)}</button>`
  ).join('');
}

async function selectInspectorModel(mkey) {
  APP.inspectorKey = mkey;
  document.querySelectorAll('#inspectorModelSeg .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mkey === mkey));
  renderStage3Tables();
  if (!APP.detailsCache[mkey]) {
    const res = await fetch(`/api/model_detail?key=${encodeURIComponent(mkey)}`);
    APP.detailsCache[mkey] = await res.json();
  }
  renderModelInspector(APP.detailsCache[mkey]);
}

function setCmMode(mode, btn) { APP.cmMode = mode; btn.parentElement.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active')); btn.classList.add('active'); renderModelInspector(APP.detailsCache[APP.inspectorKey]); }
function setCrMode(mode, btn) { APP.crMode = mode; btn.parentElement.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active')); btn.classList.add('active'); renderModelInspector(APP.detailsCache[APP.inspectorKey]); }

function renderModelInspector(detail) {
  const m = detail.metrics;
  const ts = m.test_summary_tuned || {};
  document.getElementById('inspectorMetaNote').textContent =
    `${detail.label} | Acc=${fmt(ts.accuracy)} | Macro F1=${fmt(ts.macro_f1_10class)} | Benign FP=${ts.benign_false_alarms} | Size=${m.model_size_kb} KB`;

  const cmObj = APP.cmMode === 'pct' ? detail.cm_pct : detail.cm_counts;
  document.getElementById('inspectorCmWrap').innerHTML = `<table class="cm-table">
    <thead><tr><th>Thật \\ Dự đoán</th>${cmObj.cols.map(c => `<th>${esc(c.slice(0,5))}</th>`).join('')}</tr></thead>
    <tbody>${cmObj.labels.map((lbl, i) => `<tr><td>${esc(lbl)}</td>${cmObj.matrix[i].map((val, j) => {
      const num = Number(val);
      const txt = APP.cmMode === 'pct' ? num.toFixed(1) : num.toLocaleString();
      return `<td style="${i===j?'font-weight:700;background:#eef4fc;':''}">${txt}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table>`;

  const crRows = APP.crMode === 'tuned' ? detail.report_tuned : detail.report_default;
  document.getElementById('inspectorCrWrap').innerHTML = `<table>
    <thead><tr><th>Lớp</th><th class="num-col">Support</th><th class="num-col">Precision</th><th class="num-col">Recall</th><th class="num-col">F1</th><th class="num-col">PR-AUC</th></tr></thead>
    <tbody>${crRows.map(r => `<tr>
      <td><strong>${esc(r.Class)}</strong></td>
      <td class="num-col">${Number(r.Support).toLocaleString()}</td>
      <td class="num-col">${fmt(r.Precision)}</td>
      <td class="num-col">${fmt(r.Recall)}</td>
      <td class="num-col"><strong>${fmt(r.F1)}</strong></td>
      <td class="num-col">${fmt(r.OvR_PR_AUC)}</td>
    </tr>`).join('')}</tbody></table>`;

  const cands = detail.candidates || [];
  document.getElementById('inspectorCandTitle').textContent = detail.key === 'xgb_10' ? '12 ứng viên 3-fold CV' : `${cands.length} ứng viên chọn trên Val`;
  if (cands.length) {
    const cCols = Object.keys(cands[0]).slice(0, 8);
    document.getElementById('inspectorCandWrap').innerHTML = `<table><thead><tr>${cCols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${
      cands.map(r => `<tr>${cCols.map(c => `<td>${typeof r[c]==='number'?Number(r[c]).toFixed(r[c]%1===0?0:4):esc(r[c])}</td>`).join('')}</tr>`).join('')
    }</tbody></table>`;
  }

  const mults = (m.val_multipliers || []).map((v, i) => `${MC_LABELS_SHORT[i]}=${v}`).join(', ');
  let extra = `<div style="font-size:12px;margin-bottom:8px;line-height:1.55;">
    <div><strong>Best Params:</strong> <span class="mono">${esc(JSON.stringify(m.best_params))}</span></div>
    <div><strong>Val Multipliers:</strong> <span class="mono">${esc(mults)}</span></div>
  </div>`;
  if (detail.feature_importance && detail.feature_importance.length) {
    const fi = detail.feature_importance.slice(0, 10);
    const pctCol = Object.keys(fi[0]).find(c => c.toLowerCase().includes('pct') || c.toLowerCase().includes('importance'));
    extra += `<div class="table-wrap"><table><thead><tr><th>#</th><th>Đặc trưng</th><th class="num-col">Tỷ trọng</th></tr></thead><tbody>${
      fi.map((f, i) => `<tr><td>${f.rank ?? i+1}</td><td class="mono">${esc(f.feature)}</td><td class="num-col">${Number(f[pctCol]).toFixed(2)}%</td></tr>`).join('')
    }</tbody></table></div>`;
  }
  document.getElementById('inspectorExtraWrap').innerHTML = extra;
}

/* ================== TAB 2: LIVE SIMULATION ================== */
function setupDropzone() {
  const dz = document.getElementById('csvDropzone');
  ['dragenter', 'dragover'].forEach(evt => dz.addEventListener(evt, e => { e.preventDefault(); dz.classList.add('dragover'); }));
  ['dragleave', 'drop'].forEach(evt => dz.addEventListener(evt, e => { e.preventDefault(); dz.classList.remove('dragover'); }));
  dz.addEventListener('drop', e => { if (e.dataTransfer?.files?.[0]) handleFilePicked(e.dataTransfer.files[0]); });
}
function showCsvError(msg) { const el = document.getElementById('csvErrorBanner'); el.style.display = msg ? 'block' : 'none'; el.textContent = msg || ''; }
function downloadSampleCsv(kind) { window.location.href = `/api/download_sample_csv?kind=${encodeURIComponent(kind)}`; }

async function handleFilePicked(file) {
  showCsvError(''); stopTimer();
  document.getElementById('statusBadge').textContent = `Đang chạy 18 mô hình trên ${file.name}...`;
  try {
    const res = await fetch(`/api/simulate_csv?filename=${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Lỗi đọc CSV');
    await activateSimulation(data);
  } catch (err) { showCsvError(err.message); }
}

async function loadSampleSimulation(kind) {
  showCsvError(''); stopTimer();
  document.getElementById('statusBadge').textContent = 'Đang chạy 18 mô hình trên tập mẫu...';
  try {
    const res = await fetch(`/api/simulate_sample?kind=${encodeURIComponent(kind)}`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Lỗi nạp mẫu');
    await activateSimulation(data);
  } catch (err) { showCsvError(err.message); }
}

async function activateSimulation(initMeta) {
  APP.sim.simId = initMeta.sim_id;
  APP.sim.nRows = initMeta.n_rows;
  APP.sim.k = Math.min(initMeta.n_rows, Number(document.getElementById('simBatchSize').value || 100));
  APP.sim.page = 1;
  APP.sim.filter = 'all';
  document.getElementById('simEmptyState').style.display = 'none';
  document.getElementById('simControlRow').style.display = 'flex';
  const si = initMeta.schema_info || {};
  const cleanTxt = (si.raw_leakage_dropped?.length) ? `CSV thô (đã tự bỏ ${si.raw_leakage_dropped.length} cột rò rỉ, sửa ${si.repaired_dur0_rows} dòng dur=0)` : '47 đặc trưng hành vi';
  const line = document.getElementById('simFileSummaryLine');
  line.style.display = 'block';
  line.innerHTML = `<strong>Nguồn:</strong> <span class="mono">${esc(initMeta.source_name)}</span> | <strong>Số luồng:</strong> ${initMeta.n_rows.toLocaleString()} | <strong>Định dạng:</strong> ${cleanTxt} | <strong>Tổng thời gian suy luận 18 mô hình:</strong> ${initMeta.total_infer_ms} ms`;
  document.getElementById('statusBadge').textContent = `Sẵn sàng: ${initMeta.n_rows.toLocaleString()} luồng (18 mô hình)`;
  applyViewModeVisibility();
  await fetchSimProgress();
}

function stopTimer() { if (APP.sim.timer) { clearInterval(APP.sim.timer); APP.sim.timer = null; } const b = document.getElementById('btnSimPlay'); if (b) b.textContent = APP.sim.k > 0 && APP.sim.k < APP.sim.nRows ? 'Tiếp tục phát' : 'Phát mô phỏng'; }
function toggleSimPlay() {
  if (!APP.sim.simId) return;
  if (APP.sim.timer) { stopTimer(); return; }
  if (APP.sim.k >= APP.sim.nRows) APP.sim.k = 0;
  document.getElementById('btnSimPlay').textContent = 'Tạm dừng';
  stepSimulation();
  APP.sim.timer = setInterval(stepSimulation, 350);
}
async function stepSimulation() {
  if (!APP.sim.simId || APP.sim.k >= APP.sim.nRows) { stopTimer(); return; }
  APP.sim.k = Math.min(APP.sim.nRows, APP.sim.k + Number(document.getElementById('simBatchSize').value || 100));
  APP.sim.page = 1;
  await fetchSimProgress();
  if (APP.sim.k >= APP.sim.nRows) stopTimer();
}
async function finishSimulation() { if (!APP.sim.simId) return; stopTimer(); APP.sim.k = APP.sim.nRows; APP.sim.page = 1; await fetchSimProgress(); }
async function resetSimulation() { if (!APP.sim.simId) return; stopTimer(); APP.sim.k = 0; APP.sim.page = 1; await fetchSimProgress(); }

function setSimViewMode(mode, btn) {
  APP.sim.viewMode = mode;
  ['viewSingleBtn','viewSplitBtn','viewStressBtn'].forEach(id => document.getElementById(id).classList.remove('active'));
  btn.classList.add('active');
  applyViewModeVisibility();
  if (APP.sim.lastData) renderSimViews(APP.sim.lastData);
}
function applyViewModeVisibility() {
  if (!APP.sim.simId) return;
  document.getElementById('simSingleView').style.display = APP.sim.viewMode === 'single' ? 'block' : 'none';
  document.getElementById('simSplitView').style.display = APP.sim.viewMode === 'split' ? 'block' : 'none';
  document.getElementById('simStressView').style.display = APP.sim.viewMode === 'stress' ? 'block' : 'none';
}
async function changeFocusModel(mkey) {
  APP.sim.focusModel = mkey;
  APP.sim.page = 1;
  document.getElementById('singleModelSelect').value = mkey;
  document.querySelectorAll('#singleModelSeg .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mkey === mkey));
  await fetchSimProgress();
}
async function changeBinaryGroup(gkey, btn) {
  APP.sim.binaryGroup = gkey;
  document.querySelectorAll('#binaryGroupSeg .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  await fetchSimProgress();
}
async function setRowFilter(val) { APP.sim.filter = val; APP.sim.page = 1; await fetchSimProgress(); }
async function changePage(d) { const nxt = APP.sim.page + d; if (nxt >= 1 && nxt <= APP.sim.totalPages) { APP.sim.page = nxt; await fetchSimProgress(); } }

async function fetchSimProgress() {
  const qs = new URLSearchParams({
    sim_id: APP.sim.simId, upto: String(APP.sim.k), focus_model: APP.sim.focusModel,
    binary_group: APP.sim.binaryGroup, filter: APP.sim.filter, page: String(APP.sim.page), page_size: '40',
  });
  const res = await fetch(`/api/sim_progress?${qs.toString()}`);
  const data = await res.json();
  if (!res.ok) { showCsvError(data.error); return; }
  APP.sim.lastData = data;
  APP.sim.totalPages = data.total_pages;
  renderSimViews(data);
}

function renderSimViews(data) {
  const pct = data.n_rows > 0 ? (data.k / data.n_rows * 100) : 0;
  document.getElementById('simProgressFill').style.width = pct.toFixed(1) + '%';
  document.getElementById('simProgressText').textContent = `${data.k.toLocaleString()} / ${data.n_rows.toLocaleString()}`;
  renderPostAudit(data);
  if (APP.sim.viewMode === 'single') renderSingleView(data);
  else if (APP.sim.viewMode === 'split') renderSplitView(data);
  else renderStressView(data);
}

function renderPostAudit(data) {
  const box = document.getElementById('postSimAuditBox');
  if (!data.finished) {
    box.style.display = (data.raw_label_mode === 'none' && data.has_dataset_audit && data.k > 0) ? 'block' : 'none';
    if (box.style.display === 'block') box.innerHTML = `<div class="panel-note">Đang chạy mô phỏng ẩn nhãn (${data.k}/${data.n_rows}) — sẽ tự đối chiếu nhãn thật NF-UNSW-NB15-v3 khi chạy xong 100%.</div>`;
    return;
  }
  const pa = data.post_audit;
  if (!pa || !pa.available) { box.style.display = 'block'; box.innerHTML = '<div class="panel-note">Hoàn tất suy luận (tệp CSV không có nhãn thật để đối chiếu).</div>'; return; }
  box.style.display = 'block';
  const orS = data.or_ensemble;
  box.innerHTML = `<div style="font-size:13px;line-height:1.6;">
    <strong>Tổng kết đối chiếu thực tế (${esc(pa.focus_label)} — ${pa.n_rows.toLocaleString()} luồng):</strong>
    Accuracy = <strong>${fmt(pa.focus_accuracy)}</strong> | Macro F1 (10 lớp) = <strong>${fmt(pa.focus_macro_f1)}</strong> | 5-Target F1 = <strong>${fmt(pa.focus_target5_f1)}</strong> |
    Bắt tấn công: <strong>${pa.focus_tp}/${pa.true_attack_total}</strong> (${pa.focus_attack_recall_pct}%) | Báo giả Benign: <strong>${pa.focus_fp}/${pa.true_benign_total}</strong> (${pa.focus_benign_fpr_pct}%).<br>
    <strong>So với bộ dò nhị phân (${esc(data.binary_group)}):</strong> Mixed Macro F1 rớt về <strong style="color:var(--red);">${fmt(orS.mixed_macro_f1)}</strong> (tổng <strong>${orS.total_cross_fp ?? '—'}</strong> lượt báo nhầm chéo), nhưng OR-Ensemble vẫn đạt F1 = <strong>${fmt(orS.or_f1)}</strong>.
  </div>`;
}

function renderSingleView(data) {
  const focus = data.per_model.find(m => m.key === data.focus_model) || data.per_model[0];
  document.getElementById('singleModelTitle').textContent = focus.label;
  document.getElementById('singleModelBadge').style.display = focus.is_main ? 'inline-block' : 'none';
  const ev = focus.eval || {};
  document.getElementById('singleKpiStrip').innerHTML = `
    <div class="meta-box"><div class="meta-label">Đã xử lý</div><div class="meta-val num">${focus.n_processed.toLocaleString()}</div><div class="meta-sub">${focus.batch_time_ms} ms batch</div></div>
    <div class="meta-box"><div class="meta-label">Cảnh báo tấn công</div><div class="meta-val num">${focus.n_alerts.toLocaleString()}</div><div class="meta-sub">${focus.alert_rate_pct}% luồng</div></div>
    <div class="meta-box"><div class="meta-label">Accuracy</div><div class="meta-val num">${fmt(ev.accuracy)}</div><div class="meta-sub">Recall chung: ${ev.attack_recall_pct ?? '—'}%</div></div>
    <div class="meta-box main-box"><div class="meta-label">Macro F1 / 5-Target</div><div class="meta-val num">${fmt(ev.macro_f1)} / ${fmt(ev.target5_f1)}</div><div class="meta-sub">Trên mẫu đã chạy</div></div>
    <div class="meta-box"><div class="meta-label">Báo giả Benign</div><div class="meta-val num">${ev.benign_fp ?? '—'}</div><div class="meta-sub">FPR = ${ev.benign_fpr_pct ?? '—'}%</div></div>`;

  const maxC = Math.max(1, ...focus.class_dist.map(d => d.count));
  document.getElementById('singleClassDist').innerHTML = focus.class_dist.map(d => `
    <div style="margin-bottom:6px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;"><span>${esc(d.class_name)}</span><span class="mono">${d.count.toLocaleString()}</span></div>
      <div class="bar-bg"><div class="bar-fg" style="width:${(d.count/maxC*100).toFixed(1)}%;background:${d.class_name==='Benign'?'#166534':'var(--primary)'};"></div></div>
    </div>`).join('');

  const cmBox = document.getElementById('singleLiveCmBox');
  if (focus.cm_live) {
    cmBox.style.display = 'block';
    const actIds = [];
    for (let i = 0; i < 10; i++) {
      const rs = focus.cm_live[i].reduce((a,b)=>a+b, 0);
      const cs = focus.cm_live.reduce((a,r)=>a+r[i], 0);
      if (rs > 0 || cs > 0) actIds.push(i);
    }
    document.getElementById('singleLiveCmWrap').innerHTML = `<table class="cm-table">
      <thead><tr><th>Thật \\ Đ</th>${actIds.map(i=>`<th>${MC_LABELS_SHORT[i].slice(0,5)}</th>`).join('')}</tr></thead>
      <tbody>${actIds.map(i=>`<tr><td>${MC_LABELS_SHORT[i]}</td>${actIds.map(j=>`<td style="${i===j?'font-weight:700;background:#eef4fc;':''}">${focus.cm_live[i][j]}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  } else cmBox.style.display = 'none';

  document.getElementById('singlePageInfo').textContent = `Trang ${data.page}/${data.total_pages} (${data.total_filtered} dòng)`;
  document.getElementById('singleFlowBody').innerHTML = data.rows.map(r => {
    const p = r.preds[data.focus_model];
    const fired = r.fired_detectors.length ? `<span class="tag tag-warn">${esc(r.fired_detectors.join(', '))}</span>` : '<span class="tag tag-neutral">0</span>';
    return `<tr class="clickable" onclick="inspectRow(${r.idx}, 'singleRowInspector')">
      <td class="mono">#${r.idx}</td>
      <td class="mono">${esc(r.proto)} ${r.src_port}&rarr;${r.dst_port}</td>
      <td class="num-col">${r.dur_ms} ms</td>
      <td>${r.true_label ? esc(r.true_label) : '—'}</td>
      <td><span class="tag ${p.pred==='Benign'?'tag-safe':'tag-atk'}">${esc(p.pred)}</span> (${p.prob}%)</td>
      <td>${fired}</td>
    </tr>`;
  }).join('');
}

function renderSplitView(data) {
  const liveMc = APP.overview?.live_mc_models || data.per_model.map(m => ({key: m.key, label: m.label}));
  document.getElementById('splitGrid3').innerHTML = data.per_model.map(m => {
    const ev = m.eval || {};
    return `<div class="model-pane ${m.is_main?'main-pane':''}">
      <div style="display:flex;justify-content:space-between;align-items:center;"><strong>${esc(m.label)}</strong>${m.is_main?'<span class="tag tag-main">Chính</span>':''}</div>
      <div class="pane-kpis">
        <div><div class="pk-label">Acc</div><div class="pk-val">${fmt(ev.accuracy)}</div></div>
        <div><div class="pk-label">Macro F1</div><div class="pk-val">${fmt(ev.macro_f1)}</div></div>
        <div><div class="pk-label">Benign FP</div><div class="pk-val">${ev.benign_fp ?? '—'}</div></div>
        <div><div class="pk-label">Time</div><div class="pk-val">${m.batch_time_ms}ms</div></div>
      </div>
    </div>`;
  }).join('');
  document.getElementById('splitPageInfo').textContent = `${data.page}/${data.total_pages}`;
  document.getElementById('splitFlowHead').innerHTML = `<tr><th>#</th><th>Luồng mạng</th><th>Nhãn thật</th>${liveMc.map(m=>`<th>${esc(m.label)}</th>`).join('')}</tr>`;
  document.getElementById('splitFlowBody').innerHTML = data.rows.map(r => `<tr class="clickable" onclick="inspectRow(${r.idx}, 'splitRowInspector')">
    <td class="mono">#${r.idx}</td>
    <td class="mono">${esc(r.proto)} ${r.src_port}&rarr;${r.dst_port}</td>
    <td>${r.true_label ? esc(r.true_label) : '—'}</td>
    ${liveMc.map(m => {
      const p = r.preds[m.key];
      return `<td><span class="tag ${p.pred==='Benign'?'tag-safe':'tag-atk'}">${esc(p.pred)}</span> (${p.prob}%)</td>`;
    }).join('')}
  </tr>`).join('');
}

function renderStressView(data) {
  const orS = data.or_ensemble;
  document.getElementById('stressKpiStrip').innerHTML = `
    <div class="meta-box"><div class="meta-label">Mixed Macro F1 (5 bộ dò)</div><div class="meta-val num" style="color:var(--red);">${fmt(orS.mixed_macro_f1)}</div><div class="meta-sub">Sụp đổ khi có nhiều họ tấn công</div></div>
    <div class="meta-box"><div class="meta-label">Tổng cảnh báo chéo (8 họ khác)</div><div class="meta-val num" style="color:var(--red);">${orS.total_cross_fp ?? '—'}</div><div class="meta-sub">Số lần 5 bộ dò báo nhầm lẫn nhau</div></div>
    <div class="meta-box main-box"><div class="meta-label">OR-Ensemble F1 (Benign vs Any)</div><div class="meta-val num" style="color:var(--primary);">${fmt(orS.or_f1)}</div><div class="meta-sub">Prec=${fmt(orS.or_precision)} | Rec=${fmt(orS.or_recall)}</div></div>
    <div class="meta-box"><div class="meta-label">OR Báo giả Benign</div><div class="meta-val num">${orS.fp_benign ?? '—'}</div><div class="meta-sub">Bỏ sót tấn công: ${orS.fn_attack ?? '—'}</div></div>
    <div class="meta-box"><div class="meta-label">M3 XGBoost 10 lớp (Đối chứng)</div><div class="meta-val num" style="color:var(--green);">${fmt(data.per_model[0].eval?.macro_f1)}</div><div class="meta-sub">5-Target F1: ${fmt(data.per_model[0].eval?.target5_f1)}</div></div>`;

  document.getElementById('stressTableWrap').innerHTML = `<table>
    <thead><tr><th>Bộ dò nhị phân</th><th class="num-col">K / Ngưỡng</th><th class="num-col">Support thật</th><th class="num-col">TP (Đúng lớp)</th><th class="num-col">FP (Benign)</th><th class="num-col">FP (Báo chéo 8 Attack khác)</th><th class="num-col">Mixed Prec</th><th class="num-col">Mixed Recall</th><th class="num-col">Mixed F1</th></tr></thead>
    <tbody>${data.binary_stress.map(r => `<tr>
      <td><strong>${esc(r.attack)}</strong></td>
      <td class="num-col mono">${r.k_feats} / ${r.threshold}</td>
      <td class="num-col">${r.support ?? '—'}</td>
      <td class="num-col">${r.tp ?? '—'}</td>
      <td class="num-col">${r.fp_benign ?? '—'}</td>
      <td class="num-col" style="color:var(--red);font-weight:700;">${r.fp_cross_attack ?? '—'}</td>
      <td class="num-col">${fmt(r.precision)}</td>
      <td class="num-col">${fmt(r.recall)}</td>
      <td class="num-col"><strong style="color:var(--red);">${fmt(r.mixed_f1)}</strong></td>
    </tr>`).join('')}</tbody></table>`;
}

async function inspectRow(rowIdx, targetId) {
  const reveal = APP.sim.lastData?.finished ? '1' : '0';
  const res = await fetch(`/api/inspect_row?sim_id=${encodeURIComponent(APP.sim.simId)}&row=${rowIdx}&reveal=${reveal}`);
  const d = await res.json();
  const box = document.getElementById(targetId);
  box.style.display = 'block';
  box.innerHTML = `
    <div class="panel-header" style="margin-bottom:10px;">
      <div><strong>Soi luồng #${d.idx}</strong> ${d.true_label ? `— Nhãn thật: <span class="tag tag-main">${esc(d.true_label)}</span>` : ''}</div>
      <button class="btn" onclick="document.getElementById('${targetId}').style.display='none'">Đóng</button>
    </div>
    <div class="grid-3" style="margin-bottom:12px;">
      ${d.mc_models.map(m => `<div style="border:1px solid var(--border);border-radius:5px;padding:10px;">
        <div style="font-weight:600;margin-bottom:4px;">${esc(m.label)} &rarr; <span class="tag ${m.pred==='Benign'?'tag-safe':'tag-atk'}">${esc(m.pred)}</span></div>
        ${m.top_probs.map(tp => `<div style="display:flex;justify-content:space-between;font-size:12px;"><span>${esc(tp.class_name)}</span><span class="mono">${tp.prob_pct}%</span></div>`).join('')}
      </div>`).join('')}
    </div>
    <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Phản ứng của 15 bộ dò nhị phân (Giai đoạn 1 &amp; 2) trên chính luồng này:</div>
    <div class="grid-3" style="margin-bottom:12px;">
      ${Object.values(d.bin_reactions).map(g => `<div style="border:1px solid var(--border);border-radius:5px;padding:8px;">
        <div style="font-size:12px;font-weight:600;margin-bottom:4px;">${esc(g.label)}</div>
        ${g.detectors.map(dt => `<div style="display:flex;justify-content:space-between;font-size:11.5px;padding:1px 0;">
          <span>${esc(dt.attack)}</span>
          <span><span class="mono">${dt.prob_pct}%</span> (th=${dt.threshold_pct}%) <span class="tag ${dt.fired?'tag-atk':'tag-safe'}">${dt.fired?'BÁO':'Âm'}</span></span>
        </div>`).join('')}
      </div>`).join('')}
    </div>
    <div style="font-size:12px;"><strong>16 đặc trưng chính:</strong> ${d.features.map(f=>`<span class="mono" style="margin-right:10px;">${esc(f.name)}=<strong>${f.value}</strong></span>`).join('')}</div>`;
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

initApp();
</script>
</body>
</html>
"""


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, default=_json_default, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, body: bytes, ctype: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/health":
                    self._send_json({
                        "status": "ok",
                        "live_models": 15 + len(state.live_mc_specs),
                        "load_rf_10": state.load_rf_10,
                        "load_sec": state.load_sec,
                    })
                    return
                if path.startswith("/assets/"):
                    key = unquote(path[len("/assets/"):])
                    fpath = state.allowed_figures.get(key)
                    if fpath is None or not fpath.exists():
                        self._send_json({"error": "Asset not found"}, status=404)
                        return
                    self._send_bytes(fpath.read_bytes(), "image/png")
                    return
                if path == "/api/overview":
                    self._send_json({
                        "load_sec": state.load_sec,
                        "load_rf_10": state.load_rf_10,
                        "mc_models": [{"key": k, "label": lbl} for k, lbl in MC_MODEL_SPECS],
                        "live_mc_models": [{"key": k, "label": lbl} for k, lbl in state.live_mc_specs],
                        **state.overview_data,
                    })
                    return
                if path == "/api/model_detail":
                    key = qs.get("key", ["xgb_10"])[0]
                    if key not in state.mc_details:
                        self._send_json({"error": "Unknown model key"}, status=404)
                        return
                    self._send_json(state.mc_details[key])
                    return
                if path == "/api/sim_progress":
                    sim_id = qs.get("sim_id", [""])[0]
                    upto = int(qs.get("upto", ["0"])[0])
                    focus = qs.get("focus_model", ["xgb_10"])[0]
                    bgrp = qs.get("binary_group", ["m2_xgb"])[0]
                    rflt = qs.get("filter", ["all"])[0]
                    page = int(qs.get("page", ["1"])[0])
                    psize = int(qs.get("page_size", ["40"])[0])
                    self._send_json(state.get_sim_progress(sim_id, upto, focus, bgrp, rflt, page, psize))
                    return
                if path == "/api/inspect_row":
                    sim_id = qs.get("sim_id", [""])[0]
                    row_num = int(qs.get("row", ["1"])[0])
                    reveal = qs.get("reveal", ["0"])[0] == "1"
                    self._send_json(state.inspect_sim_row(sim_id, row_num, reveal=reveal))
                    return
                if path == "/api/download_sample_csv":
                    kind = qs.get("kind", ["mixed"])[0]
                    f = state.sample_csv_files.get(kind, state.sample_csv_files["mixed"])
                    self._send_bytes(
                        f.read_bytes(),
                        "text/csv; charset=utf-8",
                        extra_headers={"Content-Disposition": f'attachment; filename="{f.name}"'},
                    )
                    return
                self._send_json({"error": "Not found"}, status=404)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/api/simulate_sample":
                    kind = qs.get("kind", ["mixed"])[0]
                    df_s = state.samples.get(kind, state.samples["mixed"]).copy()
                    res = state.run_batch_simulation(
                        df_s,
                        source_name=f"Held-out sample ({kind}, {len(df_s)} rows)",
                        schema_info={"raw_leakage_dropped": [], "repaired_dur0_rows": 0, "n_rows": len(df_s)},
                    )
                    self._send_json(res)
                    return
                if path == "/api/simulate_csv":
                    clen = int(self.headers.get("Content-Length", "0"))
                    if clen > MAX_UPLOAD_BYTES:
                        self._send_json({"error": f"File quá lớn (>{MAX_UPLOAD_BYTES // (1024*1024)} MB)."}, status=413)
                        return
                    raw_bytes = self.rfile.read(clen) if clen > 0 else b""
                    fname = unquote(qs.get("filename", ["uploaded.csv"])[0])
                    df_clean, schema_info = state.parse_and_clean_csv(raw_bytes)
                    res = state.run_batch_simulation(df_clean, source_name=fname, schema_info=schema_info)
                    self._send_json(res)
                    return
                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def main() -> None:
    default_port = int(os.environ.get("PORT", "7860"))
    parser = argparse.ArgumentParser(description="NF-UNSW-NB15-v3 3-Stage IDS Web App")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()

    state = AppState()
    n_live = 15 + len(state.live_mc_specs)
    print(f"Loaded {n_live} live models (load_rf_10={state.load_rf_10}) in {state.load_sec}s.")
    print(f"Serving at http://{args.host}:{args.port}")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.serve_forever()


if __name__ == "__main__":
    main()
