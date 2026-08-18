"""
AI-Based Mental Wellness Risk Prediction System
================================================
College Minor Project
Backend: Flask + scikit-learn (Random Forest Classifier)
Dataset: Synthetic educational dataset (in-memory only)
No external database, no persistent storage.
"""

import sys
import io
# Force UTF-8 output on Windows to avoid cp1252 UnicodeEncodeError
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────
# Flask App
# ─────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────
# 1. CREATE SYNTHETIC EDUCATIONAL DATASET
# ─────────────────────────────────────────────
def create_dataset():
    """
    Creates a synthetic dataset representing realistic lifestyle patterns.
    Features:
        sleep_hours       (0–14)
        work_study_hours  (0–16)
        screen_time       (0–16)
        physical_activity (0–8)
        sleep_quality     (1–5)
        stress_level      (1–10)
        social_interaction(0–12)
        mood_rating       (1–10)
    Target: risk_level -> Low, Moderate, High
    """
    np.random.seed(42)
    n = 500  # number of samples

    data = []

    # ── LOW RISK profiles (healthy lifestyle)
    for _ in range(170):
        data.append({
            'sleep_hours':        np.random.uniform(7, 9),
            'work_study_hours':   np.random.uniform(4, 8),
            'screen_time':        np.random.uniform(1, 4),
            'physical_activity':  np.random.uniform(3, 8),
            'sleep_quality':      np.random.randint(4, 6),
            'stress_level':       np.random.randint(1, 4),
            'social_interaction': np.random.uniform(3, 8),
            'mood_rating':        np.random.randint(7, 11),
            'risk_level':         'Low'
        })

    # ── MODERATE RISK profiles (mixed lifestyle)
    for _ in range(165):
        data.append({
            'sleep_hours':        np.random.uniform(5, 7),
            'work_study_hours':   np.random.uniform(7, 11),
            'screen_time':        np.random.uniform(4, 8),
            'physical_activity':  np.random.uniform(1, 3),
            'sleep_quality':      np.random.randint(2, 4),
            'stress_level':       np.random.randint(4, 7),
            'social_interaction': np.random.uniform(1, 4),
            'mood_rating':        np.random.randint(4, 7),
            'risk_level':         'Moderate'
        })

    # ── HIGH RISK profiles (poor lifestyle)
    for _ in range(165):
        data.append({
            'sleep_hours':        np.random.uniform(0, 5),
            'work_study_hours':   np.random.uniform(10, 16),
            'screen_time':        np.random.uniform(8, 16),
            'physical_activity':  np.random.uniform(0, 1),
            'sleep_quality':      np.random.randint(1, 3),
            'stress_level':       np.random.randint(7, 11),
            'social_interaction': np.random.uniform(0, 2),
            'mood_rating':        np.random.randint(1, 4),
            'risk_level':         'High'
        })

    df = pd.DataFrame(data)
    return df


# ─────────────────────────────────────────────
# 2. TRAIN THE ML MODEL
# ─────────────────────────────────────────────
def train_model(df):
    """
    Trains a Random Forest Classifier on the synthetic dataset.
    Returns: trained model, label encoder, training accuracy, test accuracy.
    """
    feature_cols = [
        'sleep_hours', 'work_study_hours', 'screen_time',
        'physical_activity', 'sleep_quality', 'stress_level',
        'social_interaction', 'mood_rating'
    ]

    X = df[feature_cols].values
    y = df['risk_level'].values

    # Encode string labels to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)  # High=0, Low=1, Moderate=2

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=8,
        min_samples_split=5
    )
    model.fit(X_train, y_train)

    # Accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return model, le, round(accuracy * 100, 2)


# ─────────────────────────────────────────────
# 3. CALCULATE RISK SCORE (0–100)
# ─────────────────────────────────────────────
def calculate_risk_score(model, le, input_features):
    """
    Uses model.predict_proba() to compute a risk score between 0–100.
    Maps: Low → 0–34, Moderate → 35–64, High → 65–100
    """
    features_array = np.array(input_features).reshape(1, -1)
    proba = model.predict_proba(features_array)[0]  # probability for each class

    # Map class indices to class names
    classes = le.classes_  # e.g. ['High', 'Low', 'Moderate']
    proba_dict = {cls: prob for cls, prob in zip(classes, proba)}

    p_low      = proba_dict.get('Low', 0)
    p_moderate = proba_dict.get('Moderate', 0)
    p_high     = proba_dict.get('High', 0)

    # Weighted score: Low contributes low score, High contributes high score
    raw_score = (p_low * 17) + (p_moderate * 49) + (p_high * 82)
    score = int(round(raw_score))

    # Clamp 0–100
    score = max(0, min(100, score))

    # Determine category from probabilities
    predicted_class_index = int(model.predict(features_array)[0])
    risk_category = le.inverse_transform([predicted_class_index])[0]

    return score, risk_category


# ─────────────────────────────────────────────
# 4. CONTRIBUTING FACTORS
# ─────────────────────────────────────────────
def get_contributing_factors(inputs):
    """
    Identifies lifestyle factors that may be contributing to risk.
    Based on the user's actual input values.
    Does NOT imply medical causation.
    """
    factors = []

    if inputs['sleep_hours'] < 6:
        factors.append({
            'icon': '😴',
            'label': 'Low Sleep Duration',
            'detail': f"You reported {inputs['sleep_hours']:.1f} hours of sleep. Recommended is 7–9 hours."
        })

    if inputs['work_study_hours'] > 10:
        factors.append({
            'icon': '💼',
            'label': 'High Work/Study Hours',
            'detail': f"You reported {inputs['work_study_hours']:.1f} hours of work/study per day."
        })

    if inputs['screen_time'] > 6:
        factors.append({
            'icon': '📱',
            'label': 'High Screen Time',
            'detail': f"You reported {inputs['screen_time']:.1f} hours of screen time per day."
        })

    if inputs['physical_activity'] < 1.5:
        factors.append({
            'icon': '🏃',
            'label': 'Low Physical Activity',
            'detail': f"You reported only {inputs['physical_activity']:.1f} hours of physical activity."
        })

    if inputs['sleep_quality'] <= 2:
        quality_map = {1: 'Very Poor', 2: 'Poor', 3: 'Average', 4: 'Good', 5: 'Excellent'}
        factors.append({
            'icon': '🌙',
            'label': 'Poor Sleep Quality',
            'detail': f"Your sleep quality is rated as {quality_map.get(int(inputs['sleep_quality']), 'Unknown')}."
        })

    if inputs['stress_level'] >= 7:
        factors.append({
            'icon': '⚡',
            'label': 'High Stress Level',
            'detail': f"You reported a stress level of {inputs['stress_level']:.0f}/10."
        })

    if inputs['social_interaction'] < 2:
        factors.append({
            'icon': '👥',
            'label': 'Low Social Interaction',
            'detail': f"You reported only {inputs['social_interaction']:.1f} hours of social interaction."
        })

    if inputs['mood_rating'] <= 3:
        factors.append({
            'icon': '😔',
            'label': 'Low Mood Rating',
            'detail': f"You rated your mood as {inputs['mood_rating']:.0f}/10."
        })

    if not factors:
        factors.append({
            'icon': '✅',
            'label': 'No Major Risk Factors Detected',
            'detail': 'Your reported lifestyle indicators are within healthy ranges.'
        })

    return factors


# ─────────────────────────────────────────────
# 5. PERSONALIZED SUGGESTIONS
# ─────────────────────────────────────────────
def get_recommendations(inputs, risk_category):
    """
    Generates simple, personalized wellness suggestions based on user inputs.
    Does NOT provide medical treatment or medication advice.
    """
    suggestions = []

    if inputs['sleep_hours'] < 6:
        suggestions.append({
            'icon': '🛏️',
            'title': 'Improve Sleep Duration',
            'text': 'Try to get 7–9 hours of sleep each night. Set a consistent bedtime to help regulate your sleep cycle.'
        })

    if inputs['sleep_quality'] <= 2:
        suggestions.append({
            'icon': '🌙',
            'title': 'Enhance Sleep Quality',
            'text': 'Avoid screens 30 minutes before bedtime. Keep your room cool, dark, and quiet for better sleep quality.'
        })

    if inputs['screen_time'] > 6:
        suggestions.append({
            'icon': '📵',
            'title': 'Reduce Screen Time',
            'text': 'Consider the 20-20-20 rule: every 20 minutes, look at something 20 feet away for 20 seconds. Schedule screen-free hours.'
        })

    if inputs['physical_activity'] < 1.5:
        suggestions.append({
            'icon': '🚶',
            'title': 'Increase Physical Activity',
            'text': 'Aim for at least 30 minutes of moderate activity daily. A short walk, yoga, or stretching can make a big difference.'
        })

    if inputs['stress_level'] >= 7:
        suggestions.append({
            'icon': '🧘',
            'title': 'Manage Stress Levels',
            'text': 'Practice deep breathing, mindfulness, or journaling. Short breaks during work/study can also help reduce stress.'
        })

    if inputs['social_interaction'] < 2:
        suggestions.append({
            'icon': '💬',
            'title': 'Increase Social Connection',
            'text': 'Connecting with friends, family, or colleagues — even briefly — can improve mood and reduce feelings of isolation.'
        })

    if inputs['work_study_hours'] > 10:
        suggestions.append({
            'icon': '⏰',
            'title': 'Balance Work & Rest',
            'text': 'Long hours without breaks can lead to burnout. Try the Pomodoro technique: 25 minutes of work, 5-minute breaks.'
        })

    if inputs['mood_rating'] <= 3:
        suggestions.append({
            'icon': '🌟',
            'title': 'Boost Your Mood',
            'text': 'Engage in activities you enjoy. Spending time in nature, listening to music, or talking to someone you trust can help lift your mood.'
        })

    if risk_category == 'Low' and not suggestions:
        suggestions.append({
            'icon': '🎉',
            'title': 'Keep Up the Great Work!',
            'text': 'Your lifestyle indicators look healthy. Continue maintaining your current habits and stay consistent.'
        })

    if not suggestions:
        suggestions.append({
            'icon': '💡',
            'title': 'General Wellness Tips',
            'text': 'Stay hydrated, maintain regular routines, and practice gratitude daily to support overall wellbeing.'
        })

    return suggestions


# ─────────────────────────────────────────────
# INITIALIZE MODEL AT STARTUP
# ─────────────────────────────────────────────
print("[*] Creating synthetic dataset...")
df = create_dataset()

print("[*] Training Random Forest model...")
MODEL, LABEL_ENCODER, MODEL_ACCURACY = train_model(df)

print(f"[OK] Model trained! Accuracy: {MODEL_ACCURACY}%")
print(f"[OK] Dataset size: {len(df)} samples")


# ─────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Single route: GET → show form, POST → process & return results.
    """
    result = None
    error  = None

    if request.method == 'POST':
        try:
            # ── Parse inputs
            sleep_hours        = float(request.form.get('sleep_hours', 0))
            work_study_hours   = float(request.form.get('work_study_hours', 0))
            screen_time        = float(request.form.get('screen_time', 0))
            physical_activity  = float(request.form.get('physical_activity', 0))
            sleep_quality      = int(request.form.get('sleep_quality', 3))
            stress_level       = float(request.form.get('stress_level', 5))
            social_interaction = float(request.form.get('social_interaction', 0))
            mood_rating        = float(request.form.get('mood_rating', 5))

            # ── Validate ranges
            if not (0 <= sleep_hours <= 14):
                raise ValueError("Sleep hours must be between 0 and 14.")
            if not (0 <= work_study_hours <= 16):
                raise ValueError("Work/Study hours must be between 0 and 16.")
            if not (0 <= screen_time <= 16):
                raise ValueError("Screen time must be between 0 and 16.")
            if not (0 <= physical_activity <= 8):
                raise ValueError("Physical activity must be between 0 and 8.")
            if sleep_quality not in [1, 2, 3, 4, 5]:
                raise ValueError("Sleep quality must be 1–5.")
            if not (1 <= stress_level <= 10):
                raise ValueError("Stress level must be between 1 and 10.")
            if not (0 <= social_interaction <= 12):
                raise ValueError("Social interaction must be between 0 and 12.")
            if not (1 <= mood_rating <= 10):
                raise ValueError("Mood rating must be between 1 and 10.")

            # ── Build feature array
            inputs = {
                'sleep_hours':        sleep_hours,
                'work_study_hours':   work_study_hours,
                'screen_time':        screen_time,
                'physical_activity':  physical_activity,
                'sleep_quality':      sleep_quality,
                'stress_level':       stress_level,
                'social_interaction': social_interaction,
                'mood_rating':        mood_rating
            }
            feature_list = [
                sleep_hours, work_study_hours, screen_time,
                physical_activity, sleep_quality, stress_level,
                social_interaction, mood_rating
            ]

            # ── Predict
            score, risk_category = calculate_risk_score(MODEL, LABEL_ENCODER, feature_list)
            factors               = get_contributing_factors(inputs)
            suggestions           = get_recommendations(inputs, risk_category)

            # ── Risk color
            if risk_category == 'Low':
                risk_color = 'success'
                risk_emoji = '🟢'
            elif risk_category == 'Moderate':
                risk_color = 'warning'
                risk_emoji = '🟡'
            else:
                risk_color = 'danger'
                risk_emoji = '🔴'

            result = {
                'score':          score,
                'risk_category':  risk_category,
                'risk_color':     risk_color,
                'risk_emoji':     risk_emoji,
                'factors':        factors,
                'suggestions':    suggestions,
                'model_accuracy': MODEL_ACCURACY,
                'inputs':         inputs,
                # Sleep quality label for display
                'sleep_quality_label': {1:'Very Poor',2:'Poor',3:'Average',4:'Good',5:'Excellent'}.get(sleep_quality, 'N/A')
            }

        except ValueError as ve:
            error = str(ve)
        except Exception as ex:
            error = f"An unexpected error occurred: {str(ex)}"

    return render_template(
        'index.html',
        result=result,
        error=error,
        model_accuracy=MODEL_ACCURACY
    )


# ─────────────────────────────────────────────
# HEALTH CHECK ROUTE (for UptimeRobot)
# ─────────────────────────────────────────────
import time as _time
_START_TIME = _time.time()

@app.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint for uptime monitoring services (e.g. UptimeRobot).
    Returns HTTP 200 with a JSON body containing:
      - status:         "ok"
      - uptime_seconds: seconds since the server started
      - model_accuracy: accuracy of the trained ML model (%)
      - timestamp:      current UTC ISO-8601 timestamp
    UptimeRobot setup:
      Monitor Type : HTTP(s) - Keyword
      URL          : https://<your-domain>/health
      Keyword      : "ok"
    """
    from datetime import datetime, timezone
    return jsonify({
        'status':          'ok',
        'uptime_seconds':  round(_time.time() - _START_TIME, 2),
        'model_accuracy':  MODEL_ACCURACY,
        'timestamp':       datetime.now(timezone.utc).isoformat()
    }), 200


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)

