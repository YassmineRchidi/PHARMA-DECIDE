from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "reports" / "dashboard_data.json"
MANIFEST_FILE = BASE_DIR / "data" / "dataset_manifest_v4.json"


def _load_payload() -> dict[str, Any]:
    payload = json.loads(DATA_FILE.read_text(encoding="utf-8-sig"))
    manifest = (
        json.loads(MANIFEST_FILE.read_text(encoding="utf-8-sig"))
        if MANIFEST_FILE.exists()
        else {}
    )
    payload["manifest"] = {
        "version": manifest.get("dataset_version", "v4"),
        "filename": manifest.get("filename", "Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx"),
        "sha256": manifest.get("sha256", "non renseigné"),
    }
    return payload


def _filter_rows(rows: list[dict[str, Any]], args: Any) -> list[dict[str, Any]]:
    group = args.get("group", "ALL")
    status = args.get("status", "ALL")
    country = args.get("country", "ALL")
    q = (args.get("q") or "").strip().lower()
    max_risk = args.get("max_risk", type=float)

    out = []
    for r in rows:
        if group != "ALL" and r.get("dominant_product_group") != group:
            continue
        if status != "ALL" and r.get("electre_status") != status:
            continue
        if country != "ALL" and r.get("country") != country:
            continue
        if max_risk is not None and float(r.get("risk_pred_ml_mean", 0.0)) > max_risk:
            continue
        if q:
            hay = f"{r.get('supplier_id', '')} {r.get('supplier_name', '')} {r.get('country', '')}".lower()
            if q not in hay:
                continue
        out.append(r)
    return out


@app.route("/")
def index() -> Any:
    if not DATA_FILE.exists():
        return "Exécutez d'abord : python src/mcda_pipeline.py --data data/Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx --strict-sha", 500

    payload = _load_payload()
    all_rows = payload.get("all_suppliers", [])
    rows = _filter_rows(all_rows, request.args)
    countries = sorted({r.get("country", "") for r in all_rows if r.get("country")})

    filters = {
        "group": request.args.get("group", "ALL"),
        "status": request.args.get("status", "ALL"),
        "country": request.args.get("country", "ALL"),
        "q": request.args.get("q", ""),
        "max_risk": request.args.get("max_risk", ""),
    }
    return render_template(
        "index.html",
        payload=payload,
        rows=rows,
        countries=countries,
        filters=filters,
    )


@app.route("/api/suppliers")
def api_suppliers() -> Any:
    if not DATA_FILE.exists():
        return jsonify({"error": "dashboard_data.json introuvable"}), 404
    payload = _load_payload()
    rows = _filter_rows(payload.get("all_suppliers", []), request.args)
    return jsonify({
        "count": len(rows),
        "ml_metrics": payload.get("ml_metrics", {}),
        "sensitivity": payload.get("sensitivity", {}),
        "manifest": payload.get("manifest", {}),
        "suppliers": rows,
    })


@app.route("/export.csv")
def export_csv() -> Response:
    if not DATA_FILE.exists():
        return Response("Données indisponibles", status=404)
    payload = _load_payload()
    rows = _filter_rows(payload.get("all_suppliers", []), request.args)

    cols = [
        "supplier_id", "supplier_name", "country", "dominant_product_group",
        "electre_status", "electre_veto_reason", "C1_qualite", "C2_livraison",
        "C3_risque", "C4_prix", "C5_transport", "C6_capacite",
        "risk_pred_ml_mean", "topsis_score_static", "rank_static",
        "topsis_score_ml", "rank_ml",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

    return Response(
        buf.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=pharma_decide_filtre.csv"},
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)