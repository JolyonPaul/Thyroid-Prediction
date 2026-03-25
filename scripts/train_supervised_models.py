import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier


NUMERIC_COLUMNS = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']
DROP_COLUMNS = ['TBG']
EXCLUDED_TARGET_COLUMNS = {'binaryClass', 'cluster', 'thyroidClass'}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train thyroid classifiers from a supervised multiclass target.'
    )
    parser.add_argument('--data', required=True, help='Path to the source CSV file.')
    parser.add_argument(
        '--target',
        default='diagnosis',
        help='Name of the multiclass diagnosis column to train on.',
    )
    parser.add_argument(
        '--models-dir',
        default='Models',
        help='Directory where trained artefacts should be written.',
    )
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors='ignore')
    return df


def validate_target(df: pd.DataFrame, target_column: str) -> pd.Series:
    if target_column not in df.columns:
        available = ', '.join(df.columns)
        raise ValueError(
            f"Target column '{target_column}' was not found. Available columns: {available}"
        )

    if target_column in EXCLUDED_TARGET_COLUMNS:
        raise ValueError(
            f"Refusing to train on '{target_column}'. This column is not a true multiclass "
            'diagnosis target for supervised learning.'
        )

    y = df[target_column]
    non_null_classes = y.dropna().unique()
    if len(non_null_classes) < 3:
        raise ValueError(
            f"Target '{target_column}' has only {len(non_null_classes)} non-null class(es). "
            'A real multiclass diagnosis label is required.'
        )
    return y


def build_features(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    X = df.drop(columns=[target_column], errors='ignore').copy()
    X = X.drop(columns=DROP_COLUMNS, errors='ignore')

    numeric_cols = X.select_dtypes(include=np.number).columns
    categorical_cols = X.select_dtypes(exclude=np.number).columns

    if len(numeric_cols) > 0:
        num_imputer = SimpleImputer(strategy='median')
        X.loc[:, numeric_cols] = num_imputer.fit_transform(X[numeric_cols])

    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        X.loc[:, categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

    return pd.get_dummies(X, drop_first=True)


def train_models(X_train_scaled, y_train, class_count: int):
    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight='balanced',
    )
    rf_model.fit(X_train_scaled, y_train)

    xgb_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softprob',
        num_class=class_count,
        random_state=42,
        eval_metric='mlogloss',
    )
    xgb_model.fit(X_train_scaled, y_train)

    cat_model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function='MultiClass',
        verbose=0,
        random_state=42,
    )
    cat_model.fit(X_train_scaled, y_train)

    stack_model = StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
            (
                'xgb',
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective='multi:softprob',
                    num_class=class_count,
                    random_state=42,
                    eval_metric='mlogloss',
                ),
            ),
            (
                'cat',
                CatBoostClassifier(
                    iterations=300,
                    learning_rate=0.05,
                    depth=6,
                    loss_function='MultiClass',
                    verbose=0,
                    random_state=42,
                ),
            ),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
    )
    stack_model.fit(X_train_scaled, y_train)

    return rf_model, xgb_model, cat_model, stack_model


def main():
    args = parse_args()

    data_path = Path(args.data)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    y_raw = validate_target(df, args.target)
    X = build_features(df, args.target)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf_model, xgb_model, cat_model, stack_model = train_models(
        X_train_scaled,
        y_train,
        class_count=len(label_encoder.classes_),
    )

    print('Random Forest')
    print(classification_report(y_test, rf_model.predict(X_test_scaled)))
    print('XGBoost')
    print(classification_report(y_test, xgb_model.predict(X_test_scaled)))
    print('CatBoost')
    print(classification_report(y_test, cat_model.predict(X_test_scaled)))
    print('Stacking')
    print(classification_report(y_test, stack_model.predict(X_test_scaled)))

    joblib.dump(rf_model, models_dir / 'random_forest_model.pkl')
    joblib.dump(xgb_model, models_dir / 'xgboost_model.pkl')
    joblib.dump(cat_model, models_dir / 'catboost_model.pkl')
    joblib.dump(stack_model, models_dir / 'stacking_model.pkl')
    joblib.dump(scaler, models_dir / 'scaler.pkl')
    joblib.dump(label_encoder, models_dir / 'label_encoder.pkl')
    joblib.dump(list(X.columns), models_dir / 'feature_columns.pkl')

    print(f'Saved artefacts to {models_dir.resolve()}')


if __name__ == '__main__':
    main()
