import numpy as np
import pandas as pd

# Exact feature order as fitted in the scaler
FEATURE_COLUMNS = [
    'age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI',
    'sex_M',
    'on thyroxine_t', 'query on thyroxine_t', 'on antithyroid medication_t',
    'sick_t', 'pregnant_t', 'thyroid surgery_t', 'I131 treatment_t',
    'query hypothyroid_t', 'query hyperthyroid_t', 'lithium_t', 'goitre_t',
    'tumor_t', 'hypopituitary_t', 'psych_t',
    'TSH measured_t', 'T3 measured_t', 'TT4 measured_t',
    'T4U measured_t', 'FTI measured_t',
    'referral source_SVHC', 'referral source_SVHD',
    'referral source_SVI', 'referral source_other',
]

# Referral source base category (dropped by get_dummies drop_first=True)
REFERRAL_BASE = 'STMW'
REFERRAL_DUMMIES = ['SVHC', 'SVHD', 'SVI', 'other']

# Medians taken from the notebook preprocessing after numeric coercion/fillna.
# Using the same defaults at inference keeps the Flask app aligned with training.
NUMERIC_DEFAULTS = {
    'age': 54.0,
    'TSH': 1.4,
    'T3': 2.0,
    'TT4': 103.0,
    'T4U': 0.98,
    'FTI': 107.0,
}

# t/f checkbox field names as they appear in the HTML form (form_name → feature_suffix)
TF_FIELD_MAP = {
    'on_thyroxine':            'on thyroxine_t',
    'query_on_thyroxine':      'query on thyroxine_t',
    'on_antithyroid_med':      'on antithyroid medication_t',
    'sick':                    'sick_t',
    'pregnant':                'pregnant_t',
    'thyroid_surgery':         'thyroid surgery_t',
    'i131_treatment':          'I131 treatment_t',
    'query_hypothyroid':       'query hypothyroid_t',
    'query_hyperthyroid':      'query hyperthyroid_t',
    'lithium':                 'lithium_t',
    'goitre':                  'goitre_t',
    'tumor':                   'tumor_t',
    'hypopituitary':           'hypopituitary_t',
    'psych':                   'psych_t',
    'tsh_measured':            'TSH measured_t',
    't3_measured':             'T3 measured_t',
    'tt4_measured':            'TT4 measured_t',
    't4u_measured':            'T4U measured_t',
    'fti_measured':            'FTI measured_t',
}


def build_feature_vector(form):
    """
    Convert raw HTML form data into the 30-column feature DataFrame
    expected by the scaler, following the notebook's preprocessing exactly.

    Boolean checkboxes send value 't' when checked; absent when unchecked.
    """
    row = {}

    # --- Numeric hormone values ---
    for col in ('age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI'):
        default_value = NUMERIC_DEFAULTS[col]
        try:
            raw_value = form.get(col, '')
            row[col] = float(raw_value) if raw_value not in (None, '') else default_value
        except ValueError:
            row[col] = default_value

    # --- Sex dummy (F is dropped base; M → sex_M = 1) ---
    row['sex_M'] = 1 if form.get('sex') == 'M' else 0

    # --- t/f checkbox features ---
    for form_key, feature_col in TF_FIELD_MAP.items():
        row[feature_col] = 1 if form.get(form_key) == 't' else 0

    # --- Referral source one-hot (STMW is the dropped base category) ---
    ref = form.get('referral_source', REFERRAL_BASE)
    for val in REFERRAL_DUMMIES:
        row[f'referral source_{val}'] = 1 if ref == val else 0

    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    return df
