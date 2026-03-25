import os
import sys
import warnings

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_SITE_PACKAGES = os.path.join(BASE_DIR, '.venv', 'Lib', 'site-packages')
if os.path.isdir(VENV_SITE_PACKAGES) and VENV_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_SITE_PACKAGES)

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from utils.preprocess import build_feature_vector, FEATURE_COLUMNS

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
try:
    import tensorflow as tf
    import keras
    TF_AVAILABLE = True
except BaseException as exc:
    tf = None
    keras = None
    TF_AVAILABLE = False
    print(f'[ThyroApp] Warning - TensorFlow/Keras unavailable, ANN models disabled: {exc}')


if TF_AVAILABLE:
    @keras.saving.register_keras_serializable(package='ThyroApp')
    class ExpandDims(keras.layers.Layer):
        def __init__(self, axis=1, **kwargs):
            super().__init__(**kwargs)
            self.axis = axis

        def call(self, inputs):
            return tf.expand_dims(inputs, axis=self.axis)

        def get_config(self):
            return {**super().get_config(), 'axis': self.axis}
else:
    class ExpandDims:
        pass


MODELS_DIR = os.path.join(BASE_DIR, 'Models')

scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))
rf_model = joblib.load(os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
xgb_model = joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
cat_model = joblib.load(os.path.join(MODELS_DIR, 'catboost_model.pkl'))
stack_model = joblib.load(os.path.join(MODELS_DIR, 'stacking_model.pkl'))

ann_model = None
trans_model = None
if TF_AVAILABLE:
    try:
        ann_model = keras.models.load_model(os.path.join(MODELS_DIR, 'ann_model.h5'))
    except BaseException as exc:
        print(f'[ThyroApp] Warning - could not load ann_model.h5: {exc}')

    try:
        trans_model = keras.models.load_model(
            os.path.join(MODELS_DIR, 'transformer_model.h5'),
            custom_objects={'ExpandDims': ExpandDims},
        )
    except BaseException as exc:
        print(f'[ThyroApp] Warning - could not load transformer_model.h5: {exc}')

CLASSES = label_encoder.classes_.tolist()
BINARY_CLASSES = ['normal', 'thyroid_condition']
DISPLAY_LABELS = {
    'normal': 'Normal',
    'thyroid_condition': 'Thyroid Condition Detected',
}

print(
    '[ThyroApp] Loaded saved models. The UI now presents a binary prediction result: '
    'normal vs thyroid condition.'
)

_FEATURE_LABELS = {
    'age': 'Age',
    'TSH': 'TSH level',
    'T3': 'T3 level',
    'TT4': 'TT4 level',
    'T4U': 'T4U uptake',
    'FTI': 'Free T4 Index (FTI)',
    'sex_M': 'Sex: Male',
    'on thyroxine_t': 'On thyroxine',
    'query on thyroxine_t': 'Query: on thyroxine',
    'on antithyroid medication_t': 'On antithyroid medication',
    'sick_t': 'Sick',
    'pregnant_t': 'Pregnant',
    'thyroid surgery_t': 'Had thyroid surgery',
    'I131 treatment_t': 'I131 treatment',
    'query hypothyroid_t': 'Query: hypothyroid',
    'query hyperthyroid_t': 'Query: hyperthyroid',
    'lithium_t': 'Lithium use',
    'goitre_t': 'Goitre',
    'tumor_t': 'Tumor',
    'hypopituitary_t': 'Hypopituitary',
    'psych_t': 'Psychological symptoms',
    'TSH measured_t': 'TSH was measured',
    'T3 measured_t': 'T3 was measured',
    'TT4 measured_t': 'TT4 was measured',
    'T4U measured_t': 'T4U was measured',
    'FTI measured_t': 'FTI was measured',
    'referral source_SVHC': 'Referral: SVHC',
    'referral source_SVHD': 'Referral: SVHD',
    'referral source_SVI': 'Referral: SVI',
    'referral source_other': 'Referral: other',
}


app = Flask(__name__)
app.jinja_env.globals['zip'] = zip


def _decode(encoded_label):
    return label_encoder.inverse_transform([int(encoded_label)])[0]


def _resolve_class_name(raw_label):
    if isinstance(raw_label, bytes):
        raw_label = raw_label.decode()
    if isinstance(raw_label, str):
        return raw_label
    if isinstance(raw_label, (int, np.integer)):
        return _decode(raw_label)
    raise TypeError(f'Unsupported class label type: {type(raw_label)!r}')


def _binary_bucket(class_name):
    text = str(class_name).strip().lower()
    if text in {'n', 'normal', 'negative', 'healthy'}:
        return 'normal'
    if 'normal' in text and 'abnormal' not in text:
        return 'normal'
    if text in {'p', 'positive', 'thyroid_condition', 'thyroid condition'}:
        return 'thyroid_condition'
    if any(token in text for token in ('hyper', 'hypo', 'thyroid', 'disease', 'condition', 'abnormal')):
        return 'thyroid_condition'
    return 'thyroid_condition'


def _sigmoid_to_binary(probabilities, model_name):
    probs = np.asarray(probabilities, dtype=float).ravel()
    if len(CLASSES) != 2 or probs.size != 1:
        raise ValueError(
            f'{model_name} returned {probs.size} probability columns, but binary sigmoid handling '
            f'requires 1 column and exactly 2 app classes.'
        )

    positive_prob = float(np.clip(probs[0], 0.0, 1.0))
    negative_prob = 1.0 - positive_prob
    class_to_prob = {
        'normal': negative_prob,
        'thyroid_condition': positive_prob,
    }
    aligned = [class_to_prob.get(_binary_bucket(class_name), 0.0) for class_name in CLASSES]
    predicted_class = CLASSES[int(np.argmax(aligned))]
    return aligned, predicted_class


def _align_probabilities(probabilities, model_classes=None, model_name='model'):
    probs = np.asarray(probabilities, dtype=float).ravel()

    if model_classes is None:
        if probs.size == 1 and len(CLASSES) == 2:
            return _sigmoid_to_binary(probs, model_name)
        if len(probs) != len(CLASSES):
            raise ValueError(
                f'{model_name} returned {len(probs)} probability columns, '
                f'but the app expects {len(CLASSES)} classes: {CLASSES}. '
                'The saved model likely needs to be re-exported from training.'
            )
        predicted_class = CLASSES[int(np.argmax(probs))]
        return probs.tolist(), predicted_class

    if len(model_classes) != len(probs):
        raise ValueError(
            f'{model_name} class metadata length ({len(model_classes)}) does not '
            f'match probability columns ({len(probs)}).'
        )

    aligned = np.zeros(len(CLASSES), dtype=float)
    for raw_label, prob in zip(model_classes, probs):
        class_name = _resolve_class_name(raw_label)
        if class_name not in CLASSES:
            raise ValueError(
                f'{model_name} returned unknown class {class_name!r}. '
                f'Expected one of {CLASSES}.'
            )
        aligned[CLASSES.index(class_name)] = float(prob)

    predicted_class = CLASSES[int(np.argmax(aligned))]
    return aligned.tolist(), predicted_class


def _collapse_to_binary(probabilities, class_names=None):
    names = class_names or CLASSES
    collapsed = {'normal': 0.0, 'thyroid_condition': 0.0}
    for class_name, prob in zip(names, probabilities):
        collapsed[_binary_bucket(class_name)] += float(prob)

    total = sum(collapsed.values()) or 1.0
    ordered = [collapsed[class_name] / total for class_name in BINARY_CLASSES]
    prediction = BINARY_CLASSES[int(np.argmax(ordered))]
    return ordered, prediction


def _binary_result(model_name, aligned_probabilities):
    probabilities, prediction = _collapse_to_binary(aligned_probabilities, CLASSES)
    return {
        'name': model_name,
        'prediction': prediction,
        'display_prediction': DISPLAY_LABELS[prediction],
        'probabilities': probabilities,
        'confidence': round(max(probabilities) * 100, 1),
    }


def compute_shap(x_scaled_df, predicted_binary_class: str, top_n: int = 8) -> list:
    from catboost import Pool

    pool = Pool(x_scaled_df)
    shap_matrix = np.array(cat_model.get_feature_importance(pool, type='ShapValues'))

    if shap_matrix.ndim == 3:
        target_indices = [
            index for index, class_name in enumerate(CLASSES)
            if _binary_bucket(class_name) == predicted_binary_class
        ]
        if not target_indices:
            target_indices = [int(np.argmax([1 if _binary_bucket(name) == predicted_binary_class else 0 for name in CLASSES]))]
        sv_for_binary = shap_matrix[0, target_indices, :-1].sum(axis=0)
    else:
        sv_for_binary = shap_matrix[0, :-1]
        if predicted_binary_class == 'normal':
            sv_for_binary = -sv_for_binary

    features = list(FEATURE_COLUMNS)
    order = np.argsort(np.abs(sv_for_binary))[::-1][:top_n]
    max_abs = max(abs(sv_for_binary[i]) for i in order) or 1.0

    result = []
    for i in order:
        value = float(sv_for_binary[i])
        result.append({
            'label': _FEATURE_LABELS.get(features[i], features[i]),
            'raw_name': features[i],
            'shap_value': round(value, 4),
            'direction': 'increase' if value > 0 else 'decrease',
            'bar_pct': round(abs(value) / max_abs * 100, 1),
        })
    return result


def _append_model_result(results, model_name, predictor):
    try:
        native_probs = predictor()
        results.append(_binary_result(model_name, native_probs))
    except Exception as exc:
        print(f'[ThyroApp] Warning - skipping {model_name}: {exc}')


def run_predictions(x_scaled):
    results = []

    _append_model_result(
        results,
        'Random Forest',
        lambda: _align_probabilities(
            rf_model.predict_proba(x_scaled)[0],
            getattr(rf_model, 'classes_', None),
            model_name='Random Forest',
        )[0],
    )

    _append_model_result(
        results,
        'XGBoost',
        lambda: _align_probabilities(
            xgb_model.predict_proba(x_scaled)[0],
            getattr(xgb_model, 'classes_', None),
            model_name='XGBoost',
        )[0],
    )

    _append_model_result(
        results,
        'CatBoost',
        lambda: _align_probabilities(
            cat_model.predict_proba(x_scaled)[0],
            getattr(cat_model, 'classes_', None),
            model_name='CatBoost',
        )[0],
    )

    if ann_model is not None:
        _append_model_result(
            results,
            'ANN',
            lambda: _align_probabilities(
                ann_model.predict(x_scaled, verbose=0)[0],
                model_name='ANN',
            )[0],
        )

    if trans_model is not None:
        _append_model_result(
            results,
            'Transformer',
            lambda: _align_probabilities(
                trans_model.predict(x_scaled, verbose=0)[0],
                model_name='Transformer',
            )[0],
        )

    _append_model_result(
        results,
        'Stacking Ensemble',
        lambda: _align_probabilities(
            stack_model.predict_proba(x_scaled)[0],
            getattr(stack_model, 'classes_', None),
            model_name='Stacking Ensemble',
        )[0],
    )

    if not results:
        raise ValueError('No compatible model predictions were available.')

    return results


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        df = build_feature_vector(request.form)
        x_scaled = scaler.transform(df)

        all_results = run_predictions(x_scaled)
        primary = next((result for result in all_results if result['name'] == 'Stacking Ensemble'), all_results[0])

        x_scaled_df = pd.DataFrame(x_scaled, columns=FEATURE_COLUMNS)
        shap_factors = compute_shap(x_scaled_df, primary['prediction'], top_n=8)

        return render_template(
            'result.html',
            primary=primary,
            all_results=all_results,
            classes=BINARY_CLASSES,
            class_labels=DISPLAY_LABELS,
            confidence=primary['confidence'],
            shap_factors=shap_factors,
            predicted_class=primary['prediction'],
        )
    except Exception as exc:
        return render_template('index.html', error=str(exc))


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
