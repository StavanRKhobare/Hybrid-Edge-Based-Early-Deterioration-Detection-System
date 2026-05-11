"""
DGAT-CrossAttn Sepsis Predictor  ·  Flask Application
======================================================
Professional GUI for showcasing the trained DGAT model.
"""

import os, json, time
from flask import Flask, render_template, jsonify, request, send_from_directory
from model import InferenceEngine, DGAT_CrossAttn, count_parameters
from model import N_FEATURES, SEQ_LEN, HIDDEN_DIM, DROPOUT

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(BASE_DIR, "model")
TRAIN_DATA_DIR = os.path.join(BASE_DIR, "training_setA")
TEST_DATA_DIR  = os.path.join(BASE_DIR, "training_setB")
RESULT_JSON    = os.path.join(MODEL_DIR, "DGAT-CrossAttn_result.json")

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

print("\n==================================================")
print("   DGAT-CrossAttn Sepsis Predictor · Loading...")
print("==================================================\n")

engine = InferenceEngine(MODEL_DIR, TRAIN_DATA_DIR, device="cpu")

# Pre-compute param count
_tmp = DGAT_CrossAttn(N_FEATURES, SEQ_LEN, HIDDEN_DIM, DROPOUT)
PARAM_COUNT = count_parameters(_tmp)
del _tmp

print(f"  > Model parameters: {PARAM_COUNT:,}")
print(f"  > Server ready!\n")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/model_info")
def model_info():
    """Return model architecture details and training metrics."""
    # Load training results
    results = {}
    if os.path.isfile(RESULT_JSON):
        with open(RESULT_JSON) as f:
            results = json.load(f)

    return jsonify({
        "model_name": "DGAT-CrossAttn",
        "full_name": "Dynamic Graph Attention Network with Cross-Attention Bridge",
        "parameters": PARAM_COUNT,
        "architecture": {
            "input": f"{N_FEATURES} clinical features × {SEQ_LEN} time steps",
            "components": [
                {"name": "1D CNN", "detail": f"Conv1d({N_FEATURES}→{HIDDEN_DIM}, k=7, pad=3) + BatchNorm + ReLU", "simple": "Compresses raw vital-sign measurements into a compact, meaningful representation using local pattern detection."},
                {"name": "Feature GAT", "detail": f"2-layer GAT over {HIDDEN_DIM} feature nodes", "simple": "Learns which clinical features (e.g., heart rate, blood pressure) are most relevant to each other for a given patient."},
                {"name": "Time GAT", "detail": f"2-layer GAT over {SEQ_LEN} temporal nodes", "simple": "Learns how different time points in the patient’s record relate to one another, capturing temporal trends."},
                {"name": "Cross-Attention", "detail": "4-head bidirectional cross-attention bridge", "simple": "Combines information from both feature relationships and temporal relationships to form a unified patient representation."},
                {"name": "GRU", "detail": f"GRU({HIDDEN_DIM*3}→{HIDDEN_DIM}) temporal aggregation", "simple": "Aggregates the full sequence of time steps into a single summary vector representing the patient's overall condition."},
                {"name": "MLP Head", "detail": f"Linear({HIDDEN_DIM}→{HIDDEN_DIM}→1) + Dropout", "simple": "The final classifier that takes the summary vector and outputs the sepsis risk probability."},
            ],
        },
        "hyperparameters": {
            "hidden_dim": HIDDEN_DIM,
            "seq_len": SEQ_LEN,
            "n_features": N_FEATURES,
            "dropout": DROPOUT,
            "n_heads": 4,
            "lookahead": "6 hours",
        },
        "training_results": results,
    })


@app.route("/api/patients")
def list_patients():
    """List available patients from the test set."""
    dataset = request.args.get("dataset", "test")
    if dataset == "train":
        base = TRAIN_DATA_DIR
    else:
        base = TEST_DATA_DIR

    # Find the subdirectory containing .psv files
    psv_dir = base
    for sub in os.listdir(base):
        full = os.path.join(base, sub)
        if os.path.isdir(full):
            psv_dir = full
            break

    files = sorted([f for f in os.listdir(psv_dir) if f.endswith(".psv")])
    return jsonify({"patients": files, "count": len(files), "directory": psv_dir})


@app.route("/api/predict", methods=["POST"])
def predict():
    """Run inference on a single patient."""
    data = request.get_json()
    patient_file = data.get("patient_file")
    dataset = data.get("dataset", "test")

    if dataset == "train":
        base = TRAIN_DATA_DIR
    else:
        base = TEST_DATA_DIR

    # Find psv subdirectory
    psv_dir = base
    for sub in os.listdir(base):
        full = os.path.join(base, sub)
        if os.path.isdir(full):
            psv_dir = full
            break

    filepath = os.path.join(psv_dir, patient_file)
    if not os.path.isfile(filepath):
        return jsonify({"error": f"File not found: {patient_file}"}), 404

    t0 = time.time()
    result = engine.predict_patient(filepath)
    result["inference_time_ms"] = round((time.time() - t0) * 1000, 1)
    return jsonify(result)


@app.route("/api/batch_test", methods=["POST"])
def batch_test():
    """Run batch inference on the test set."""
    data = request.get_json() or {}
    max_patients = data.get("max_patients", 200)

    t0 = time.time()
    results = engine.predict_batch(TEST_DATA_DIR, max_patients=max_patients)
    results["total_time_s"] = round(time.time() - t0, 1)
    return jsonify(results)


@app.route("/api/training_plot/<filename>")
def training_plot(filename):
    """Serve saved training plot images."""
    allowed = {"learning_curves.png", "roc_pr_curves.png", "comparison_bar.png"}
    if filename not in allowed:
        return jsonify({"error": "Not found"}), 404
    return send_from_directory(MODEL_DIR, filename)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
