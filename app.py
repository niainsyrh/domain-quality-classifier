# app.py — Full Flask Dashboard with Upload, Preview & Download

import os, io, re, math, uuid, sys
from collections import Counter
from datetime import datetime

from flask import Flask, request, redirect, url_for, render_template_string, send_file, flash, session
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
import joblib
import tldextract
from scipy.sparse import csr_matrix

# ============ CONFIG ============
MODEL_PATH = r"C:\Users\Insyirah\Documents\domains\domain_quality_saved.joblib"
NEAP_CSV   = r"C:\Users\Insyirah\Documents\domains\NEAP_list.csv"
NEAP_COL   = "NEAP"

UPLOAD_DIR = "uploads"
EXPORT_DIR = "exports"
ALLOWED_EXT = {"csv"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "dev-secret-change-me"
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# ============ CORE HELPERS ============
def extract_core(domain: str) -> str:
    ext = tldextract.extract(str(domain))
    return (ext.domain or "").lower()

def shannon_entropy(s: str) -> float:
    if not s: return 0.0
    counts = Counter(s)
    probs  = [c/len(s) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)

def load_wordset(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return {w.strip().lower() for w in f if w.strip().isalpha()}
    except FileNotFoundError:
        return set()

EN_WORDS = load_wordset("english-text.txt")
MS_WORDS = load_wordset("malay-text.txt")
ALL_WORDS = EN_WORDS.union(MS_WORDS)

def longest_dict_match(name: str, max_probe_len=20) -> int:
    parts = re.split(r"[-_]", name)
    for p in parts:
        for sub in re.split(r"\d+", p):
            sub = sub.lower()
            n = len(sub)
            if n < 3:
                continue
            for L in range(min(max_probe_len, n), 2, -1):
                for i in range(0, n - L + 1):
                    if sub[i:i+L] in ALL_WORDS:
                        return L
    return 0

vowels = set("aeiou")
consonants = set("bcdfghjklmnpqrstvwxyz")
_SHORT_OK = re.compile(r"^(?:[bcdfghjklmnpqrstvwxyz]?[aeiou][bcdfghjklmnpqrstvwxyz][aeiou]|[aeiou][bcdfghjklmnpqrstvwxyz][aeiou][bcdfghjklmnpqrstvwxyz])$")

def is_short_pronounceable(s: str) -> bool:
    s = s.lower()
    if not re.fullmatch(r"[a-z]{3,4}", s): return False
    vcnt = sum(c in vowels for c in s)
    cons_runs = max((len(m.group(0)) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", s)), default=0)
    ent = shannon_entropy(s)
    return (vcnt >= 2) and (cons_runs <= 2) and bool(_SHORT_OK.match(s)) and (ent <= 3.6)

def is_pronounceable(s: str) -> bool:
    s = s.lower()
    if not re.fullmatch(r"[a-z]+", s): return False
    L = len(s)
    if 3 <= L <= 4:
        return is_short_pronounceable(s)
    letters = len(s)
    vcnt = sum(c in vowels for c in s)
    vowel_ratio = vcnt / letters if letters else 0
    cons_runs = max((len(m.group(0)) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", s)), default=0)
    ent = shannon_entropy(s)
    return (vcnt >= 1 and 0.28 <= vowel_ratio <= 0.78 and cons_runs <= 3 and ent <= 3.8)

def basic_features(core: str):
    core = core.lower()
    L = len(core)
    if L == 0:
        return [0,0,0,0,0,0,0,0,0,0]
    digits = sum(c.isdigit() for c in core)
    letters = sum(c.isalpha() for c in core)
    hyphens = core.count('-')
    digit_ratio = digits / L
    vowel_ratio = (sum(c in vowels for c in core) / max(1, letters)) if letters else 0
    cons_runs = max((len(m.group(0)) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", core)), default=0)
    alt_num_letter = 1 if re.fullmatch(r"(?:[a-z]\d|\d[a-z]){3,}", core) else 0
    rep_char = 1 if re.search(r"(.)\1\1", core) else 0
    ent = shannon_entropy(core)
    ldict = longest_dict_match(core)
    return [L, digits, hyphens, digit_ratio, vowel_ratio, cons_runs, alt_num_letter, rep_char, ent, ldict]

def num_feature_matrix(series: pd.Series):
    """Custom feature extractor for domain names"""
    feats = np.vstack([basic_features(s) for s in series])
    return csr_matrix(feats)

# ============ GUARDRAILS ============
def short_is_gibberish(core: str) -> bool:
    s = core.lower()
    if not re.fullmatch(r"[a-z]+", s):  
        return True
    L = len(s)
    if L <= 2: return True
    if L <= 5:
        vcnt = sum(c in vowels for c in s)
        cons_runs = max((len(m.group(0)) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", s)), default=0)
        if vcnt < 2: return True
        if cons_runs >= 3: return True
    return False

def hyphen_has_meaning(core: str) -> bool:
    parts = [p for p in re.split(r"[-_]", core) if p]
    if len(parts) < 2:
        return False
    ok = 0
    for p in parts:
        if is_pronounceable(p) or longest_dict_match(p) >= 4:
            ok += 1
    return ok >= 1 and all(len(p) >= 2 for p in parts)

def final_label_with_guardrails(domain_core: str, model_prob_high: float) -> int:
    core = domain_core.lower()
    L, digits, hyph, digit_ratio, vowel_ratio, cons_runs, alt_num, rep_char, ent, ldict = basic_features(core)
    letters_only = bool(re.fullmatch(r"[a-z]+", core))

    if digits > 0: return 0
    if alt_num == 1: return 0
    if L <= 5 and short_is_gibberish(core): return 0
    if cons_runs >= 5 and vowel_ratio < 0.28: return 0
    if ent >= 4.2 and ldict < 4 and not letters_only: return 0
    if rep_char == 1 and ldict < 4: return 0
    if L >= 20 and ldict == 0: return 0
    if "-" in core and hyphen_has_meaning(core): return 1
    if ldict >= 5: return 1
    if letters_only and is_pronounceable(core): return 1
    if L <= 5:
        return 1 if model_prob_high >= 0.80 else 0
    else:
        return 1 if model_prob_high >= 0.50 else 0

# ============ NEAP ============
def load_neap_names(path, col):
    if not os.path.exists(path):
        print(f"[INFO] NEAP file not found: {path}")
        return set()
    df_neap = pd.read_csv(path)
    assert col in df_neap.columns, f"Column '{col}' not found in {path}"
    names = df_neap[col].astype(str).str.strip().str.lower().dropna().unique().tolist()
    return {n for n in names if n and len(n) >= 3}

NEAP_SET = load_neap_names(NEAP_CSV, NEAP_COL)
print(f"Loaded NEAP names: {len(NEAP_SET)}")

def neap_hits(core: str):
    c = core.lower()
    parts = [p for p in re.split(r"[-_]", c) if p]
    hits = set()
    for p in parts:
        if len(p) >= 3 and p in NEAP_SET:
            hits.add(p)
    for n in NEAP_SET:
        if len(n) >= 4 and n in c:
            hits.add(n)
    return sorted(hits)

# ============ LOAD MODEL ============
print("Checking model path:", os.path.abspath(MODEL_PATH), "Exists:", os.path.exists(MODEL_PATH))

if __name__ == "__main__":
    sys.modules['__main__'].num_feature_matrix = num_feature_matrix

try:
    model = joblib.load(MODEL_PATH)
    MODEL_READY = True
    print("[SUCCESS] Model loaded successfully!")
except Exception as e:
    print(f"[WARN] Could not load model '{MODEL_PATH}': {e}")
    model = None
    MODEL_READY = False

# ============ HELPER FUNCTIONS ============
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

def process_domains(df, domain_col):
    """Process domains and return results DataFrame with statistics"""
    if domain_col not in df.columns:
        raise ValueError(f"Column '{domain_col}' not found in CSV")
    
    # Extract cores
    df['core'] = df[domain_col].apply(extract_core)
    
    # Get model predictions
    probs = model.predict_proba(df[['core']])[:, 1]
    df['model_prob'] = probs
    
    # Apply guardrails
    df['final_label'] = df.apply(
        lambda row: final_label_with_guardrails(row['core'], row['model_prob']), 
        axis=1
    )
    
    # Check NEAP
    df['neap_hits'] = df['core'].apply(lambda c: ', '.join(neap_hits(c)) if neap_hits(c) else '')
    df['has_neap'] = df['neap_hits'].apply(lambda x: 'YES' if x else 'NO')
    
    # Add quality label
    df['quality'] = df['final_label'].map({1: 'High', 0: 'Low'})
    
    # Calculate statistics before filtering
    stats = {
        'total': len(df),
        'high_quality': int((df['final_label'] == 1).sum()),
        'low_quality': int((df['final_label'] == 0).sum()),
        'neap_detected': int((df['has_neap'] == 'YES').sum())
    }
    
    # Select only required columns for output
    output_cols = [domain_col, 'has_neap', 'neap_hits', 'quality']
    result_df = df[output_cols].copy()
    
    return result_df, stats

# ============ ROUTES ============
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            try:
                # Read CSV
                df = pd.read_csv(file)
                
                # Get domain column name
                domain_col = request.form.get('domain_column', 'domain')
                
                if domain_col not in df.columns:
                    flash(f"Column '{domain_col}' not found. Available columns: {', '.join(df.columns)}", 'error')
                    return redirect(request.url)
                
                # Check if model is loaded
                if not MODEL_READY or model is None:
                    flash('Model not loaded. Cannot process domains.', 'error')
                    return redirect(request.url)
                
                # Process domains
                result_df, stats = process_domains(df, domain_col)
                
                # Save result to file
                result_id = str(uuid.uuid4())
                result_path = os.path.join(EXPORT_DIR, f"{result_id}.csv")
                result_df.to_csv(result_path, index=False)
                
                # Store in session
                session['result_id'] = result_id
                session['filename'] = secure_filename(file.filename)
                session['stats'] = stats
                
                return redirect(url_for('results'))
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                flash(f'Error processing file: {str(e)}', 'error')
                return redirect(request.url)
        else:
            flash('Invalid file type. Only CSV files are allowed.', 'error')
            return redirect(request.url)
    
    return render_template_string(UPLOAD_TEMPLATE, ready=MODEL_READY, neap_count=len(NEAP_SET))

@app.route("/results")
def results():
    result_id = session.get('result_id')
    filename = session.get('filename', 'upload.csv')
    stats = session.get('stats', {})
    
    if not result_id:
        flash('No results found. Please upload a file first.', 'error')
        return redirect(url_for('index'))
    
    result_path = os.path.join(EXPORT_DIR, f"{result_id}.csv")
    
    if not os.path.exists(result_path):
        flash('Results file not found. Please upload again.', 'error')
        return redirect(url_for('index'))
    
    df = pd.read_csv(result_path)
    
    # Preview first 50 rows
    preview_df = df.head(50)
    
    return render_template_string(
        RESULTS_TEMPLATE,
        filename=filename,
        total=stats.get('total', len(df)),
        high_quality=stats.get('high_quality', 0),
        low_quality=stats.get('low_quality', 0),
        neap_detected=stats.get('neap_detected', 0),
        preview_html=preview_df.to_html(classes='table', index=False, border=0),
        result_id=result_id
    )

@app.route("/download/<result_id>")
def download(result_id):
    result_path = os.path.join(EXPORT_DIR, f"{result_id}.csv")
    
    if not os.path.exists(result_path):
        flash('File not found', 'error')
        return redirect(url_for('index'))
    
    return send_file(
        result_path,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'domain_quality_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )

# ============ HTML TEMPLATES ============
UPLOAD_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Domain Quality Checker</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
        }
        .header {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin-bottom: 20px;
            text-align: center;
        }
        .header h1 {
            color: #333;
            margin-bottom: 10px;
            font-size: 32px;
        }
        .status-box {
            display: inline-block;
            padding: 10px 20px;
            border-radius: 5px;
            margin-top: 10px;
        }
        .status-ready { background: #d4edda; color: #155724; }
        .status-error { background: #f8d7da; color: #721c24; }
        .upload-box {
            background: white;
            padding: 40px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .upload-area {
            border: 3px dashed #2a5298;
            border-radius: 10px;
            padding: 40px;
            text-align: center;
            margin-bottom: 20px;
            cursor: pointer;
            transition: all 0.3s;
        }
        .upload-area:hover {
            background: #f8f9ff;
            border-color: #1e3c72;
        }
        .upload-icon {
            font-size: 48px;
            margin-bottom: 15px;
        }
        input[type="text"] {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 5px;
            margin-bottom: 15px;
            font-size: 14px;
        }
        button {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            width: 100%;
            transition: transform 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
        }
        button:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        .alert {
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
        }
        .alert-error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        .info-text {
            color: #666;
            margin-bottom: 10px;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Domain Quality Checker</h1>
            <div class="status-box {{ 'status-ready' if ready else 'status-error' }}">
                {{ 'System Ready' if ready else '❌ System Error' }} | 
                NEAP DB: {{ neap_count }} entries
            </div>
        </div>
        
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ category }}">{{ message }}</div>
                {% endfor %}
            {% endif %}
        {% endwith %}
        
        <div class="upload-box">
            <form method="POST" enctype="multipart/form-data">
                <div class="upload-area" onclick="document.getElementById('file-input').click()">
                    <div class="upload-icon"></div>
                    <h3>Click to Upload CSV File</h3>
                    <p class="info-text">or drag and drop your file here</p>
                </div>
                <input type="file" name="file" id="file-input" accept=".csv" style="display: none;" required onchange="this.form.querySelector('button').disabled = false; this.form.querySelector('.file-name').textContent = this.files[0].name;">
                <p class="info-text file-name" style="text-align: center; font-weight: bold;">No file selected</p>
                
                <label for="domain_column" style="display: block; margin-bottom: 5px; color: #333;">Domain Column Name:</label>
                <input type="text" name="domain_column" id="domain_column" value="domain" placeholder="Enter column name (e.g., domain, url)">
                
                <button type="submit" disabled>Process Domains</button>
            </form>
        </div>
    </div>
</body>
</html>
"""

RESULTS_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Results - Domain Quality Checker</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        .header {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }
        .header h1 {
            color: #333;
            margin-bottom: 10px;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }
        .stat-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            text-align: center;
        }
        .stat-number {
            font-size: 36px;
            font-weight: bold;
            color: #2a5298;
            margin-bottom: 5px;
        }
        .stat-label {
            color: #666;
            font-size: 14px;
        }
        .preview-box {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            overflow-x: auto;
            margin-bottom: 20px;
        }
        .table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }
        .table th {
            background: #2a5298;
            color: white;
            padding: 12px;
            text-align: left;
            position: sticky;
            top: 0;
        }
        .table td {
            padding: 10px;
            border-bottom: 1px solid #eee;
        }
        .table tr:hover {
            background: #f8f9ff;
        }
        .actions {
            display: flex;
            gap: 15px;
        }
        .btn {
            flex: 1;
            padding: 15px;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            text-decoration: none;
            display: inline-block;
            text-align: center;
            transition: transform 0.2s;
        }
        .btn:hover {
            transform: translateY(-2px);
        }
        .btn-download {
            background: #28a745;
            color: white;
        }
        .btn-back {
            background: #6c757d;
            color: white;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Processing Results</h1>
            <p style="color: #666; margin-top: 10px;">File: {{ filename }}</p>
        </div>
        
        <div class="stats">
            <div class="stat-card">
                <div class="stat-number">{{ total }}</div>
                <div class="stat-label">Total Domains</div>
            </div>
            <div class="stat-card">
                <div class="stat-number" style="color: #28a745;">{{ high_quality }}</div>
                <div class="stat-label">High Quality</div>
            </div>
            <div class="stat-card">
                <div class="stat-number" style="color: #dc3545;">{{ low_quality }}</div>
                <div class="stat-label">Low Quality</div>
            </div>
            <div class="stat-card">
                <div class="stat-number" style="color: #ffc107;">{{ neap_detected }}</div>
                <div class="stat-label">NEAP Detected</div>
            </div>
        </div>
        
        <div class="preview-box">
            <h2 style="margin-bottom: 15px; color: #333;">Preview (First 50 rows)</h2>
            {{ preview_html|safe }}
        </div>
        
        <div class="actions">
            <a href="/download/{{ result_id }}" class="btn btn-download">⬇ Download Full Results (CSV)</a>
            <a href="/" class="btn btn-back"> Upload Another File</a>
        </div>
    </div>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True, port=5000)