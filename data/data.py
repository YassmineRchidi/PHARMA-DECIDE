import pandas as pd
import numpy as np
import hashlib, json

path = "Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx"
sha256 = hashlib.sha256(open(path, "rb").read()).hexdigest()
xls = pd.ExcelFile(path)
print("SHA256:", sha256)
print("Sheets:", xls.sheet_names)

dfs = {}
for s in xls.sheet_names:
    df = pd.read_excel(path, sheet_name=s)
    dfs[s] = df
    flags = [c for c in df.columns if c.endswith("_imputed_flag")]
    print(f"\n--- {s} ({df.shape[0]}x{df.shape[1]}), nulls={df.isna().sum().sum()}, flags={len(flags)} ---")
    print("Cols:", list(df.columns))
    if s in ["Completude_5_Tables", "Audit_Nettoyage", "Criteria_Annotations"]:
        print(df.to_string())