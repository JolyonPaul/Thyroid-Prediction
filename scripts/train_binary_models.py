import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
VENV_SITE_PACKAGES = BASE_DIR / '.venv' / 'Lib' / 'site-packages'
if VENV_SITE_PACKAGES.is_dir() and str(VENV_SITE_PACKAGES) not in sys.path:
    sys.path.insert(0, str(VENV_SITE_PACKAGES))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from utils.preprocess import FEATURE_COLUMNS, NUMERIC_DEFAULTS, REFERRAL_DUMMIES


TARGET_COLUMN = 'binaryClass'
POSITIVE_LABEL = 'P'
NEGATIVE_LABEL = 'N'
TF_COLUMNS = [
    'on thyroxine_t', 'query on thyroxine_t', 'on antithyroid medication_t',
    'sick_t', 'pregnant_t', 'thyroid surgery_t', 'I131 treatment_t',
    'query hypothyroid_t', 'query hyperthyroid_t', 'lithium_t', 'goitre_t',
    'tumor_t', 'hypopituitary_t', 'psych_t', 'TSH measured_t', 'T3 measured_t',
    'TT4 measured_t', 'T4U measured_t', 'FTI measured_t',
]
TF_SOURCE_MAP = {
    'on thyroxine_t': 'on thyroxine',
    'query on thyroxine_t': 'query on thyroxine',
    'on antithyroid medication_t': 'on antithyroid medication',
    'sick_t': 'sick',
    'pregnant_t': 'pregnant',
    'thyroid surgery_t': 'thyroid surgery',
    'I131 treatment_t': 'I131 treatment',
    'query hypothyroid_t': 'query hypothyroid',
    'query hyperthyroid_t': 'query hyperthyroid',
    'lithium_t': 'lithium',
    'goitre_t': 'goitre',
    'tumor_t': 'tumor',
    'hypopituitary_t': 'hypopituitary',
    'psych_t': 'psych',
    'TSH measured_t': 'TSH measured',
    'T3 measured_t': 'T3 measured',
    'TT4 measured_t': 'TT4 measured',
    'T4U measured_t': 'T4U measured',
    'FTI measured_t': 'FTI measured',
}
NUMERIC_COLUMNS = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train binary thyroid screening models using the same feature schema as the Flask app.'
    )
    parser.add_argument('--data', default='hypothyroid.csv', help='Path to the source CSV file.')
    parser.add_argument('--models-dir', default='Models', help='Directory where trained artefacts are written.')
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _to_binary_tf(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq('t').astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = pd.DataFrame(index=df.index)

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            numeric_series = pd.to_numeric(df[column], errors='coerce')
            feature_df[column] = numeric_series.fillna(NUMERIC_DEFAULTS[column])
        else:
            feature_df[column] = NUMERIC_DEFAULTS[column]

    feature_df['sex_M'] = df.get('sex', pd.Series(index=df.index, dtype='object')).astype(str).str.upper().eq('M').astype(int)

    for feature_name in TF_COLUMNS:
        source_name = TF_SOURCE_MAP[feature_name]
        if source_name in df.columns:
            feature_df[feature_name] = _to_binary_tf(df[source_name])
        else:
            feature_df[feature_name] = 0

    referral_series = df.get('referral source', pd.Series('other', index=df.index)).astype(str)
    for value in REFERRAL_DUMMIES:
        feature_df[f'referral source_{value}'] = referral_series.eq(value).astype(int)

    return feature_df.reindex(columns=FEATURE_COLUMNS, fill_value=0)


def build_target(df: pd.DataFrame):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"'{TARGET_COLUMN}' column was not found in the dataset.")

    y_raw = df[TARGET_COLUMN].astype(str).str.strip().str.upper()
    if not set(y_raw.unique()).issubset({POSITIVE_LABEL, NEGATIVE_LABEL}):
        raise ValueError('binaryClass contains unexpected values. Expected only P and N.')

    label_encoder = LabelEncoder()
    label_encoder.fit(['normal', 'thyroid_condition'])
    y = np.where(y_raw == POSITIVE_LABEL, 'thyroid_condition', 'normal')
    return label_encoder.transform(y), label_encoder


def train_models(x_train_scaled, y_train):
    rf_model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight='balanced',
    )
    rf_model.fit(x_train_scaled, y_train)

    xgb_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        random_state=42,
        eval_metric='logloss',
    )
    xgb_model.fit(x_train_scaled, y_train)

    cat_model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        verbose=0,
        random_state=42,
    )
    cat_model.fit(x_train_scaled, y_train)

    stack_model = StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=250, random_state=42, class_weight='balanced')),
            (
                'xgb',
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective='binary:logistic',
                    random_state=42,
                    eval_metric='logloss',
                ),
            ),
            (
                'cat',
                CatBoostClassifier(
                    iterations=300,
                    learning_rate=0.05,
                    depth=6,
                    loss_function='Logloss',
                    verbose=0,
                    random_state=42,
                ),
            ),
        ],
        final_estimator=LogisticRegression(max_iter=1000, class_weight='balanced'),
        cv=5,
    )
    stack_model.fit(x_train_scaled, y_train)

    return rf_model, xgb_model, cat_model, stack_model


def main():
    args = parse_args()
    data_path = Path(args.data)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    x = build_features(df)
    y, label_encoder = build_target(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    rf_model, xgb_model, cat_model, stack_model = train_models(x_train_scaled, y_train)

    print('Random Forest')
    print(classification_report(y_test, rf_model.predict(x_test_scaled), target_names=label_encoder.classes_))
    print('XGBoost')
    print(classification_report(y_test, xgb_model.predict(x_test_scaled), target_names=label_encoder.classes_))
    print('CatBoost')
    print(classification_report(y_test, cat_model.predict(x_test_scaled), target_names=label_encoder.classes_))
    print('Stacking')
    print(classification_report(y_test, stack_model.predict(x_test_scaled), target_names=label_encoder.classes_))

    joblib.dump(rf_model, models_dir / 'random_forest_model.pkl')
    joblib.dump(xgb_model, models_dir / 'xgboost_model.pkl')
    joblib.dump(cat_model, models_dir / 'catboost_model.pkl')
    joblib.dump(stack_model, models_dir / 'stacking_model.pkl')
    joblib.dump(scaler, models_dir / 'scaler.pkl')
    joblib.dump(label_encoder, models_dir / 'label_encoder.pkl')
    joblib.dump(FEATURE_COLUMNS, models_dir / 'feature_columns.pkl')

    print(f'Saved artefacts to {models_dir.resolve()}')


if __name__ == '__main__':
    main()
