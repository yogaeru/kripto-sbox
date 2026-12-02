"""
Multi-model registry for discovering and loading exported S-Box models stored under:
  models/<model_name>/
Example:
  models/wgan/
  models/rf/
  models/xgboost/
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.wgan_model import load_exported_generator


@dataclass
class ModelEntry:
    name: str
    path: str
    display_name: str
    model_type: str
    sbox_path: Optional[str]
    metadata_path: Optional[str]
    history_path: Optional[str]
    benchmarks_path: Optional[str]
    supports_live_wgan: bool
    backend_label: str
    weight_files: list[str]
    all_files: list[dict]
    metadata: Optional[dict]


def _load_json(path: Optional[str]) -> Optional[dict | list]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _find_first_existing(folder: str, candidates: list[str]) -> Optional[str]:
    for c in candidates:
        p = os.path.join(folder, c)
        if os.path.isfile(p):
            return p
    return None


def _find_sbox_npy(folder: str) -> Optional[str]:
    preferred = _find_first_existing(folder, ["sbox_wgan_best.npy", "sbox_best.npy", "sbox.npy"])
    if preferred:
        return preferred
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".npy"):
            p = os.path.join(folder, fname)
            try:
                arr = np.load(p)
                if np.asarray(arr).size == 256:
                    return p
            except Exception:
                continue
    return None


def _find_metadata_json(folder: str) -> Optional[str]:
    preferred = _find_first_existing(folder, ["sbox_wgan_metadata.json", "metadata.json"])
    if preferred:
        return preferred
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".json") and "meta" in fname.lower():
            return os.path.join(folder, fname)
    return None


def _collect_file_manifest(folder: str) -> list[dict]:
    rows = []
    for fname in sorted(os.listdir(folder)):
        fpath = os.path.join(folder, fname)
        if os.path.isfile(fpath):
            size_b = os.path.getsize(fpath)
            with open(fpath, "rb") as f:
                sha16 = hashlib.sha256(f.read()).hexdigest()[:16]
            rows.append(
                {
                    "File": fname,
                    "Ukuran": f"{size_b / 1024:.1f} KB" if size_b >= 1024 else f"{size_b} B",
                    "SHA-256 (16)": sha16,
                    "Path": fpath,
                    "Bytes": size_b,
                }
            )
    return rows


def discover_models(models_root: str) -> dict[str, ModelEntry]:
    """Scan models/<model_name>/ directories and return an ordered dictionary of ModelEntry objects."""
    entries: dict[str, ModelEntry] = {}
    if not os.path.isdir(models_root):
        return entries

    for sub in sorted(os.listdir(models_root)):
        subdir = os.path.join(models_root, sub)
        if not os.path.isdir(subdir) or sub.startswith(".") or sub.startswith("__"):
            continue

        sbox_path = _find_sbox_npy(subdir)
        meta_path = _find_metadata_json(subdir)
        hist_path = _find_first_existing(subdir, ["training_history.json"])
        bench_path = _find_first_existing(subdir, ["mandrill_benchmarks.json"])
        meta = _load_json(meta_path)
        meta_dict = meta if isinstance(meta, dict) else None

        weight_exts = (".pt", ".pth", ".npz", ".pkl", ".joblib", ".onnx", ".h5", ".keras")
        weight_files = [
            fn for fn in sorted(os.listdir(subdir)) if os.path.isfile(os.path.join(subdir, fn)) and fn.lower().endswith(weight_exts)
        ]

        supports_live_wgan = os.path.isfile(os.path.join(subdir, "crypto_wgan_generator.pt")) or os.path.isfile(
            os.path.join(subdir, "crypto_wgan_generator_weights.npz")
        )

        if supports_live_wgan:
            try:
                _, backend_label, _ = load_exported_generator(subdir)
            except Exception:
                backend_label = "WGAN Export"
            model_type = "Generative WGAN-GP"
        elif weight_files:
            backend_label = f"Artifact ({os.path.splitext(weight_files[0])[1]})"
            model_type = meta_dict.get("model_type", "Exported ML Model") if meta_dict else "Exported ML Model"
        else:
            backend_label = "S-Box Statis (.npy)"
            model_type = "S-Box Artifact"

        display_name = (
            meta_dict.get("model_name", f"Model {sub.upper()}")
            if meta_dict and meta_dict.get("model_name")
            else f"Model {sub.upper()}"
        )

        entries[sub] = ModelEntry(
            name=sub,
            path=subdir,
            display_name=display_name,
            model_type=model_type,
            sbox_path=sbox_path,
            metadata_path=meta_path,
            history_path=hist_path,
            benchmarks_path=bench_path,
            supports_live_wgan=supports_live_wgan,
            backend_label=backend_label,
            weight_files=weight_files,
            all_files=_collect_file_manifest(subdir),
            metadata=meta_dict,
        )

    return entries


def load_model_sbox(entry: ModelEntry) -> Optional[np.ndarray]:
    if not entry.sbox_path or not os.path.isfile(entry.sbox_path):
        return None
    return np.load(entry.sbox_path).astype(np.uint8).ravel()
