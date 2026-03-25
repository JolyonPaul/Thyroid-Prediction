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
import tensorflow as tf
from keras import callbacks, layers, models, optimizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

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


tf.keras.utils.set_random_seed(42)


@tf.keras.utils.register_keras_serializable(package='ThyroApp')
class ExpandDims(layers.Layer):
    def __init__(self, axis=-1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, inputs):
        return tf.expand_dims(inputs, axis=self.axis)

    def get_config(self):
        return {**super().get_config(), 'axis': self.axis}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train binary ANN and Transformer models using the same feature schema as the Flask app.'
    )
    parser.add_argument('--data', default='hypothyroid.csv', help='Path to the source CSV file.')
    parser.add_argument('--models-dir', default='Models', help='Directory where trained artefacts are written.')
    parser.add_argument('--epochs', type=int, default=40, help='Maximum number of epochs.')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size.')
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


def compute_class_weights(y_train):
    counts = np.bincount(y_train)
    total = counts.sum()
    return {
        index: total / (len(counts) * count)
        for index, count in enumerate(counts)
        if count > 0
    }


def build_ann(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.30),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.20),
        layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
    )
    return model


def build_transformer(input_dim):
    inputs = layers.Input(shape=(input_dim,))
    x = ExpandDims(axis=-1)(inputs)
    x = layers.Dense(32)(x)

    attn_output = layers.MultiHeadAttention(num_heads=4, key_dim=8, dropout=0.10)(x, x)
    x = layers.Add()([x, attn_output])
    x = layers.LayerNormalization()(x)

    ff = layers.Dense(64, activation='relu')(x)
    ff = layers.Dropout(0.15)(ff)
    ff = layers.Dense(32)(ff)
    x = layers.Add()([x, ff])
    x = layers.LayerNormalization()(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=8e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
    )
    return model


def train_one_model(model, x_train, y_train, class_weight, epochs, batch_size):
    early_stop = callbacks.EarlyStopping(
        monitor='val_auc',
        mode='max',
        patience=6,
        restore_best_weights=True,
        verbose=1,
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_auc',
        mode='max',
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1,
    )

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
    )
    return history


def evaluate_binary(model, x_test, y_test, name):
    probabilities = model.predict(x_test, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = float((predictions == y_test).mean())
    tp = int(((predictions == 1) & (y_test == 1)).sum())
    tn = int(((predictions == 0) & (y_test == 0)).sum())
    fp = int(((predictions == 1) & (y_test == 0)).sum())
    fn = int(((predictions == 0) & (y_test == 1)).sum())

    print(name)
    print(f'Accuracy: {accuracy:.4f}')
    print(f'TP={tp} TN={tn} FP={fp} FN={fn}')
    print('')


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
    x_train_scaled = scaler.fit_transform(x_train).astype('float32')
    x_test_scaled = scaler.transform(x_test).astype('float32')

    class_weight = compute_class_weights(y_train)

    ann_model = build_ann(x_train_scaled.shape[1])
    train_one_model(ann_model, x_train_scaled, y_train, class_weight, args.epochs, args.batch_size)
    evaluate_binary(ann_model, x_test_scaled, y_test, 'ANN')

    transformer_model = build_transformer(x_train_scaled.shape[1])
    train_one_model(transformer_model, x_train_scaled, y_train, class_weight, args.epochs, args.batch_size)
    evaluate_binary(transformer_model, x_test_scaled, y_test, 'Transformer')

    ann_model.save(models_dir / 'ann_model.h5')
    transformer_model.save(models_dir / 'transformer_model.h5')
    joblib.dump(scaler, models_dir / 'scaler.pkl')
    joblib.dump(label_encoder, models_dir / 'label_encoder.pkl')
    joblib.dump(FEATURE_COLUMNS, models_dir / 'feature_columns.pkl')

    print(f'Saved ANN and Transformer artefacts to {models_dir.resolve()}')


if __name__ == '__main__':
    main()
