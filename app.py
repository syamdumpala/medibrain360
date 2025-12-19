from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import pickle
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "lifedrop_secret_key"

# =====================================================
# LOAD ML MODELS (SAFE LOAD)
# =====================================================
model = None
imputer = None
SYMPTOMS = []

if os.path.exists("model.pkl"):
    model = pickle.load(open("model.pkl", "rb"))

if os.path.exists("imputer.pkl"):
    imputer = pickle.load(open("imputer.pkl", "rb"))

if os.path.exists("symptoms.pkl"):
    SYMPTOMS = pickle.load(open("symptoms.pkl", "rb"))

# =====================================================
# TEMP USER STORAGE (REPLACE WITH DB LATER)
# =====================================================
users = {}

# =====================================================
# AUTH ROUTES
# =====================================================
@app.route("/")
def home():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        if email in users and users[email] == password:
            session["user"] = email
            return redirect(url_for("dashboard"))

        return render_template("login.html", error="Invalid email or password")

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        if email in users:
            return render_template("register.html", error="User already exists")

        users[email] = password
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# =====================================================
# DASHBOARD (PROTECTED)
# =====================================================
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html")

# =====================================================
# CORE MODULE PAGES
# =====================================================
@app.route("/blood")
def blood():
    return render_template("blood.html")

@app.route("/disease")
def disease():
    return render_template("disease.html")

@app.route("/bed-availability")
def bed_availability():
    return render_template("bed.html")

@app.route("/emergency")
def emergency():
    return render_template("emergency.html")

@app.route("/medical-store")
def medical_store():
    return render_template("medical_store.html")

@app.route("/appointments")
def appointments():
    return render_template("appointments.html")

# =====================================================
# NEW MEDICAL MODULES
# =====================================================
@app.route("/staff-hiring")
def staff_hiring():
    return render_template("staff_hiring.html")

@app.route("/insurance")
def insurance():
    return render_template("insurance.html")

@app.route("/diagnostics")
def diagnostics():
    return render_template("diagnostics.html")

@app.route("/medical-tourism")
def medical_tourism():
    return render_template("medical_tourism.html")

@app.route("/education-research")
def education_research():
    return render_template("education_research.html")

# =====================================================
# ML DISEASE PREDICTION API
# =====================================================
@app.route("/predict", methods=["POST"])
def predict():
    if model is None or imputer is None or not SYMPTOMS:
        return jsonify({"error": "ML model not loaded"})

    data = request.get_json()
    user_symptoms = data.get("symptoms", [])

    input_vector = np.zeros(len(SYMPTOMS))
    for i, symptom in enumerate(SYMPTOMS):
        if symptom in user_symptoms:
            input_vector[i] = 1

    input_vector = imputer.transform([input_vector])

    disease = model.predict(input_vector)[0]
    confidence = round(np.max(model.predict_proba(input_vector)) * 100, 2)

    return jsonify({
        "disease": disease,
        "confidence": confidence,
        "decision": "Please consult a doctor for confirmation."
    })

# =====================================================
# MEDICAL CHATBOT API
# =====================================================
@app.route("/chat", methods=["POST"])
def chat():
    message = request.get_json().get("message", "").lower()

    replies = {
        "fever": "Fever may indicate infection. Drink fluids and consult a doctor if persistent.",
        "diabetes": "Diabetes affects blood sugar levels. Regular monitoring is essential.",
        "bp": "High blood pressure can cause heart issues. Reduce salt and exercise.",
        "headache": "Headaches may occur due to stress or dehydration.",
        "covid": "If you suspect COVID-19, isolate and get tested immediately."
    }

    for key in replies:
        if key in message:
            return jsonify({"reply": replies[key]})

    return jsonify({
        "reply": "🤖 I am your medical assistant. Please describe your symptoms clearly."
    })

# =====================================================
# TEST ROUTE
# =====================================================
@app.route("/test")
def test():
    return "✅ Flask is working correctly!"

# =====================================================
# RUN SERVER
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)

