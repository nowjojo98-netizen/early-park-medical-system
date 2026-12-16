"""Train the binary tremor model and evaluate it on a separate test CSV.
The target label is tremor_detected: 0=No_Tremor, 1=Tremor detected.
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

BASE = Path(__file__).resolve().parent
TRAIN_FILE = BASE / 'training_dataset_4000.csv'
TEST_FILE = BASE / 'test_dataset_1000.csv'
MODEL_FILE = BASE / 'medical_ai_model.pkl'
METRICS_FILE = BASE / 'test_metrics.json'
FEATURES = ['heart_rate_bpm','tremor_magnitude_rms_g','tremor_dom_freq_hz','emg_rms_uv']
TARGET = 'label'

train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)
for name, df in [('training', train), ('test', test)]:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f'{name} file is missing columns: {missing}')
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(f'{name} file contains missing values')

X_train, y_train = train[FEATURES], train[TARGET].astype(int)
X_test, y_test = test[FEATURES], test[TARGET].astype(int)

model = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

metrics = {
    'samples': int(len(y_test)),
    'accuracy': round(float(accuracy_score(y_test, pred) * 100), 2),
    'balanced_accuracy': round(float(balanced_accuracy_score(y_test, pred) * 100), 2),
    'confusion_matrix': confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    'classification_report': classification_report(
        y_test, pred, labels=[0, 1], target_names=['No_Tremor', 'Tremor'],
        output_dict=True, zero_division=0
    ),
    'features': FEATURES,
    'note': 'Synthetic augmentation; not a clinical validation result.'
}

joblib.dump(model, MODEL_FILE)
METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
print(json.dumps(metrics, indent=2))
print(f'\nSaved model: {MODEL_FILE}')
print(f'Saved metrics: {METRICS_FILE}')
