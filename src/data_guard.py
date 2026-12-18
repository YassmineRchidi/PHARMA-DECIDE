from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd

EXPECTED_TABLES = ["Suppliers", "Orders", "Quality", "Supplier_Risk", "Sustainability"]

def verify_dataset_sha256(xlsx_path: Path, manifest_path: Path, strict: bool = True) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    expected = manifest["sha256"].strip().lower()
    actual = hashlib.sha256(xlsx_path.read_bytes()).hexdigest().lower()
    if actual != expected:
        msg = f"SHA-256 mismatch pour {xlsx_path.name}: attendu {expected[:12]}..., obtenu {actual[:12]}..."
        if strict:
            raise ValueError(msg)
        print("[WARN]", msg)
    return actual

def resolve_dataset_path(project_root: Path, custom_path: str | None = None) -> Path:
    if custom_path:
        p = Path(custom_path)
        if p.exists():
            return p.resolve()
    candidates = [
        project_root / "data" / "Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx",
        Path.home() / "Downloads" / "Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx",
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError("Base v4 introuvable.")

def strip_imputed_flags(df: pd.DataFrame) -> Tuple[pd.DataFrame, list[str]]:
    flag_cols = [c for c in df.columns if c.endswith("_imputed_flag")]
    clean_df = df.drop(columns=flag_cols, errors="ignore").copy()
    return clean_df, flag_cols

def load_v4_dataset(xlsx_path: Path, manifest_path: Path | None = None, strict_sha: bool = True):
    if manifest_path and manifest_path.exists():
        verify_dataset_sha256(xlsx_path, manifest_path, strict=strict_sha)
    xls = pd.ExcelFile(xlsx_path)
    tables: Dict[str, pd.DataFrame] = {}
    audit_flags: Dict[str, list[str]] = {}
    for name in EXPECTED_TABLES:
        raw = pd.read_excel(xls, sheet_name=name)
        clean, flags = strip_imputed_flags(raw)
        tables[name] = clean
        audit_flags[name] = flags
    criteria_df = pd.read_excel(xls, sheet_name="Criteria_Annotations") if "Criteria_Annotations" in xls.sheet_names else pd.DataFrame()
    return tables, audit_flags, criteria_df
