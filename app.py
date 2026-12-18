from __future__ import annotations
import json
from pathlib import Path
from flask import Flask, render_template, request

app = Flask(__name__)
DATA_FILE = Path(__file__).resolve().parent / "reports" / "dashboard_data.json"

@app.route("/")
def index():
    if not DATA_FILE.exists():
        return "Exécutez d'abord: python src/mcda_pipeline.py", 500
    payload = json.loads(DATA_FILE.read_text(encoding="utf-8-sig"))
    selected_group = request.args.get("group", "ALL")
    rows = payload["all_suppliers"]
    if selected_group != "ALL":
        rows = [r for r in rows if r.get("dominant_product_group") == selected_group]
    return render_template("index.html", payload=payload, rows=rows, selected_group=selected_group)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
