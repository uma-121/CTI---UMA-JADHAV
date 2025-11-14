import os
from flask import Flask, render_template, request, redirect, url_for, jsonify, abort
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from model_utils import extract_features, predict_threat

# --- App setup ---
app = Flask(__name__)
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'cti_collector.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Simple API token for basic protection of the add endpoint.
# Set CTI_API_TOKEN environment variable before starting Flask.
API_TOKEN = os.environ.get('CTI_API_TOKEN', 'devtoken')

# --- Database model ---
class Submission(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    input_type = db.Column(db.String(20))  # url, ip, email, whatsapp, instagram, etc.
    url = db.Column(db.String(2048))
    ip = db.Column(db.String(64))
    email = db.Column(db.Text)  # reused for storing text message content
    threat_probability = db.Column(db.Float)
    source_id = db.Column(db.String(128), unique=True, nullable=True)  # optional dedupe id from scrapers
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# Create DB tables if missing
with app.app_context():
    db.create_all()

# --------------------- Routes ---------------------

# Dashboard - handles GET and POST (form submissions)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Gather form input
        url = request.form.get('url','').strip()
        ip = request.form.get('ip','').strip()
        email = request.form.get('email_content','').strip()

        # Determine type heuristically
        if email and not url and not ip:
            input_type = 'email'
        elif ip and not url:
            input_type = 'ip'
        else:
            input_type = 'url'

        # Predict threat and save
        feats = extract_features(url, ip, email)
        prob = predict_threat(feats)
        sub = Submission(input_type=input_type, url=url or None, ip=ip or None, email=email or None, threat_probability=prob)
        db.session.add(sub)
        db.session.commit()

        # Redirect to avoid duplicate POST on reload
        return redirect(url_for('index'))

    # GET: render existing submissions
    submissions = Submission.query.order_by(Submission.created_at.desc()).all()
    return render_template('index.html', submissions=submissions)

# Advanced dashboard page
@app.route('/advanced')
def advanced():
    return render_template('advanced.html')

# Filter-data endpoint for advanced dashboard (AJAX)
@app.route('/filter-data')
def filter_data():
    input_type = request.args.get('type', 'all')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    q = Submission.query
    if input_type != "all":
        q = q.filter_by(input_type=input_type)
    if start_date:
        try:
            q = q.filter(Submission.created_at >= datetime.fromisoformat(start_date))
        except Exception:
            pass
    if end_date:
        try:
            q = q.filter(Submission.created_at <= datetime.fromisoformat(end_date))
        except Exception:
            pass
    
    subs = q.order_by(Submission.created_at.asc()).all()
    
    # Pie chart counts
    malicious = sum(1 for s in subs if (s.threat_probability or 0) >= 0.5)
    benign = sum(1 for s in subs if (s.threat_probability or 0) < 0.5)
    
    # Timeline for line chart (aggregate per day)
    timeline = {}
    for s in subs:
        day = s.created_at.strftime("%Y-%m-%d")
        if day not in timeline:
            timeline[day] = {"Malicious": 0, "Benign": 0}
        if (s.threat_probability or 0) >= 0.5:
            timeline[day]["Malicious"] += 1
        else:
            timeline[day]["Benign"] += 1

    # Latest 200 entries for table (reverse to show newest first)
    rows = [{
        "id": s.id,
        "input_type": s.input_type,
        "url": s.url,
        "ip": s.ip,
        "email": s.email,
        "prob": float(s.threat_probability or 0),
        "source_id": s.source_id,
        "created_at": s.created_at.isoformat()
    } for s in subs[-200:][::-1]]

    return jsonify({
        "results": rows,
        "pie": {"Malicious": malicious, "Benign": benign},
        "timeline": timeline
    })

# --------------------- API endpoint for automated watchers ---------------------

def check_api_token():
    """Return True if Authorization header Bearer token matches API_TOKEN."""
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return False
    token = auth.split(' ', 1)[1].strip()
    return token == API_TOKEN

@app.route('/api/add', methods=['POST'])
def api_add():
    """
    Accept JSON payloads from automation scripts (Selenium watchers).
    Expected JSON:
    {
        "input_type": "whatsapp" or "instagram",
        "content": "<message text>",
        "source_id": "<optional unique id from scraper>"
    }
    Header: Authorization: Bearer <CTI_API_TOKEN>
    """
    # Basic auth check
    if not check_api_token():
        return abort(401)

    data = request.get_json(silent=True) or {}
    content = (data.get('content') or "").strip()
    input_type = (data.get('input_type') or "unknown").lower()
    source_id = data.get('source_id')  # optional dedupe identifier

    if not content:
        return jsonify({"error": "content required"}), 400

    # If source_id provided, check DB for duplicates
    if source_id:
        existing = Submission.query.filter_by(source_id=source_id).first()
        if existing:
            # Already stored ? return success with existing id and probability
            return jsonify({"status": "exists", "id": existing.id, "prob": existing.threat_probability}), 200

    # Run prediction (we pass content as 'email' text; extract_features expects url, ip, email)
    feats = extract_features("", "", content)
    prob = predict_threat(feats)

    # Persist to DB
    sub = Submission(
        input_type=input_type,
        url=None,
        ip=None,
        email=content,
        threat_probability=prob,
        source_id=source_id
    )
    db.session.add(sub)
    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        # In case unique constraint on source_id caused a race condition, check again
        if source_id:
            existing = Submission.query.filter_by(source_id=source_id).first()
            if existing:
                return jsonify({"status":"exists","id": existing.id, "prob": existing.threat_probability}), 200
        return jsonify({"error": "db error", "details": str(e)}), 500

    return jsonify({"status": "ok", "id": sub.id, "prob": prob}), 201



# --------------------- Run ---------------------
if __name__ == '__main__':
    app.run(debug=True)