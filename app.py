import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request

# Suppress TF logging before import
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import keras  # Keras 3 standalone (shipped with TF 2.16+)

from utils.preprocess import build_feature_vector, FEATURE_COLUMNS

# ---------------------------------------------------------------------------
# Custom Keras layer needed to load the transformer_model.h5 saved with an
# older tf.keras.ops.expand_dims call that serialises as "ExpandDims".
# ---------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package='ThyroApp')
class ExpandDims(keras.layers.Layer):
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, inputs):
        return tf.expand_dims(inputs, axis=self.axis)

    def get_config(self):
        return {**super().get_config(), 'axis': self.axis}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'Models')

# ---------------------------------------------------------------------------
# Load all artefacts once at startup
# ---------------------------------------------------------------------------
scaler        = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))
rf_model      = joblib.load(os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
xgb_model     = joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
cat_model     = joblib.load(os.path.join(MODELS_DIR, 'catboost_model.pkl'))
stack_model   = joblib.load(os.path.join(MODELS_DIR, 'stacking_model.pkl'))
ann_model     = keras.models.load_model(os.path.join(MODELS_DIR, 'ann_model.h5'))
# Transformer model uses a custom expand_dims; try to load, skip if it fails
try:
    trans_model = keras.models.load_model(
        os.path.join(MODELS_DIR, 'transformer_model.h5'),
        custom_objects={'ExpandDims': ExpandDims},
    )
except Exception as _e:
    print(f"[ThyroApp] Warning – could not load transformer_model.h5: {_e}")
    trans_model = None

CLASSES = label_encoder.classes_.tolist()   # ['hyperthyroid', 'hypothyroid', 'normal']

# ---------------------------------------------------------------------------
# SHAP – uses CatBoost's native ShapValues (no external SHAP library crash risk)
# ---------------------------------------------------------------------------

# Human-readable labels for the 30 feature columns
_FEATURE_LABELS = {
    'age':                           'Age',
    'TSH':                           'TSH level',
    'T3':                            'T3 level',
    'TT4':                           'TT4 level',
    'T4U':                           'T4U uptake',
    'FTI':                           'Free T4 Index (FTI)',
    'sex_M':                         'Sex: Male',
    'on thyroxine_t':                'On thyroxine',
    'query on thyroxine_t':          'Query: on thyroxine',
    'on antithyroid medication_t':   'On antithyroid medication',
    'sick_t':                        'Sick',
    'pregnant_t':                    'Pregnant',
    'thyroid surgery_t':             'Had thyroid surgery',
    'I131 treatment_t':              'I131 treatment',
    'query hypothyroid_t':           'Query: hypothyroid',
    'query hyperthyroid_t':          'Query: hyperthyroid',
    'lithium_t':                     'Lithium use',
    'goitre_t':                      'Goitre',
    'tumor_t':                       'Tumor',
    'hypopituitary_t':               'Hypopituitary',
    'psych_t':                       'Psychological symptoms',
    'TSH measured_t':                'TSH was measured',
    'T3 measured_t':                 'T3 was measured',
    'TT4 measured_t':                'TT4 was measured',
    'T4U measured_t':                'T4U was measured',
    'FTI measured_t':                'FTI was measured',
    'referral source_SVHC':          'Referral: SVHC',
    'referral source_SVHD':          'Referral: SVHD',
    'referral source_SVI':           'Referral: SVI',
    'referral source_other':         'Referral: other',
}


def compute_shap(X_scaled_df, predicted_class_name: str, top_n: int = 8) -> list:
    """
    Compute SHAP values using CatBoost's native ShapValues engine (same
    algorithm as the notebook's shap.TreeExplainer – no external crash risk).

    Returns top_n features most influential for predicted_class_name, each as:
      { label, shap_value, direction ('increase'|'decrease'), bar_pct }
    """
    from catboost import Pool

    pred_class_idx = CLASSES.index(predicted_class_name)

    # CatBoost returns shape (n_samples, n_features + 1, n_classes);
    # the last feature column is the bias/expected value – we drop it.
    pool = Pool(X_scaled_df)
    shap_matrix = cat_model.get_feature_importance(pool, type='ShapValues')
    # shap_matrix[0] shape: (n_classes, n_features + 1)
    sv_for_class = np.array(shap_matrix)[0, pred_class_idx, :-1]  # (n_features,)

    features = list(FEATURE_COLUMNS)
    order = np.argsort(np.abs(sv_for_class))[::-1][:top_n]
    max_abs = max(abs(sv_for_class[i]) for i in order) or 1.0

    result = []
    for i in order:
        val = float(sv_for_class[i])
        result.append({
            'label':      _FEATURE_LABELS.get(features[i], features[i]),
            'raw_name':   features[i],
            'shap_value': round(val, 4),
            'direction':  'increase' if val > 0 else 'decrease',
            'bar_pct':    round(abs(val) / max_abs * 100, 1),
        })
    return result

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)

# Expose Python's built-in zip to Jinja2 templates
app.jinja_env.globals['zip'] = zip


def _decode(encoded_label):
    """Safely decode a single integer label to a class name string."""
    return label_encoder.inverse_transform([int(encoded_label)])[0]


def run_predictions(X_scaled):
    """
    Run all six models and return a list of result dicts for the template.
    Each dict: { name, prediction, probabilities (list, same order as CLASSES) }
    """
    results = []

    # --- Random Forest ---
    rf_proba = rf_model.predict_proba(X_scaled)[0]
    results.append({
        'name': 'Random Forest',
        'prediction': _decode(np.argmax(rf_proba)),
        'probabilities': rf_proba.tolist(),
    })

    # --- XGBoost ---
    xgb_proba = xgb_model.predict_proba(X_scaled)[0]
    results.append({
        'name': 'XGBoost',
        'prediction': _decode(np.argmax(xgb_proba)),
        'probabilities': xgb_proba.tolist(),
    })

    # --- CatBoost ---
    cat_proba = cat_model.predict_proba(X_scaled)[0]
    results.append({
        'name': 'CatBoost',
        'prediction': _decode(np.argmax(cat_proba)),
        'probabilities': cat_proba.tolist(),
    })

    # --- ANN ---
    ann_proba = ann_model.predict(X_scaled, verbose=0)[0]
    results.append({
        'name': 'ANN',
        'prediction': _decode(np.argmax(ann_proba)),
        'probabilities': ann_proba.tolist(),
    })

    # --- Transformer (optional – may not load on all environments) ---
    if trans_model is not None:
        trans_proba = trans_model.predict(X_scaled, verbose=0)[0]
        results.append({
            'name': 'Transformer',
            'prediction': _decode(np.argmax(trans_proba)),
            'probabilities': trans_proba.tolist(),
        })

    # --- Stacking Ensemble (primary / headline result) ---
    stack_proba = stack_model.predict_proba(X_scaled)[0]
    results.append({
        'name': 'Stacking Ensemble',
        'prediction': _decode(np.argmax(stack_proba)),
        'probabilities': stack_proba.tolist(),
    })

    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        df = build_feature_vector(request.form)
        X_scaled = scaler.transform(df)

        all_results = run_predictions(X_scaled)

        # The stacking ensemble is the headline prediction
        primary = next(r for r in all_results if r['name'] == 'Stacking Ensemble')

        # Confidence = highest probability
        confidence = round(max(primary['probabilities']) * 100, 1)

        # SHAP explanation using CatBoost (same as notebook)
        X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS)
        shap_factors = compute_shap(X_scaled_df, primary['prediction'], top_n=8)

        return render_template(
            'result.html',
            primary=primary,
            all_results=all_results,
            classes=CLASSES,
            confidence=confidence,
            shap_factors=shap_factors,
            predicted_class=primary['prediction'],
        )
    except Exception as exc:
        return render_template('index.html', error=str(exc))


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
