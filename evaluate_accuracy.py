import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

FEATURE_COLS = [
    "heart_rate_bpm",
    "tremor_dom_freq_hz",
    "tremor_magnitude_rms_g",
    "emg_rms_uv",
]

LABEL_MAPPING = {
    "No_Tremor": 0,
    "Rest_Tremor": 1,
    "Postural_Kinetic_Tremor": 2,
}

TARGET_NAMES = [
    "No_Tremor (0)",
    "Rest_Tremor (1)",
    "Postural_Kinetic (2)",
]


def load_data():
    if os.path.exists("dataset.csv"):
        df = pd.read_csv("dataset.csv")
        src = "dataset.csv"
    elif os.path.exists("dataset.xlsx"):
        xls = pd.ExcelFile("dataset.xlsx")
        df = pd.read_excel("dataset.xlsx", sheet_name=xls.sheet_names[0])
        src = f"dataset.xlsx ({xls.sheet_names[0]})"
    else:
        raise FileNotFoundError("لم يتم العثور على dataset.csv أو dataset.xlsx")

    df = df.dropna(subset=FEATURE_COLS + ["tremor_type"]).copy()
    X = df[FEATURE_COLS]
    y = df["tremor_type"].map(LABEL_MAPPING)
    if y.isna().any():
        raise ValueError("توجد قيم غير معروفة في عمود tremor_type")
    return df, X, y, src


def main():
    df, X, y, src = load_data()
    print(f"المصدر: {src} | إجمالي العينات: {len(df)}")
    print("توزيع الفئات:", df["tremor_type"].value_counts().to_dict(), "\n")

    # 1. تقسيم 80% تدريب و 20% اختبار (مع الحفاظ على نسب الفئات stratify)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # فحص النموذج المحفوظ medical_ai_model.pkl
    if os.path.exists("medical_ai_model.pkl"):
        model = joblib.load("medical_ai_model.pkl")
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        correct = int((y_pred == y_test).sum())
        print(
            f"Overall Accuracy (النموذج المحفوظ على Test Set): "
            f"{acc:.2f}% ({correct}/{len(y_test)})"
        )
        print("\nClassification Report:")
        print(
            classification_report(
                y_test, y_pred, target_names=TARGET_NAMES, digits=4
            )
        )
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred), "\n")

    # 2. التحقق المتقاطع 5-Fold Cross-Validation على كامل الداتا
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        RandomForestClassifier(n_estimators=100, random_state=42),
        X,
        y,
        cv=cv,
        scoring="accuracy",
    )
    print(
        f"5-Fold Cross-Validation Mean Accuracy: "
        f"{cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)"
    )

    # 3. اختبار تحت ضوضاء قياس واقعية (Noisy Test)
    rng = np.random.default_rng(42)
    X_noisy = X_test.copy()
    sigmas = {
        "heart_rate_bpm": 2.0,
        "tremor_dom_freq_hz": 0.25,
        "tremor_magnitude_rms_g": 0.02,
        "emg_rms_uv": 25.0,
    }
    for col, s in sigmas.items():
        X_noisy[col] = np.clip(
            X_noisy[col] + rng.normal(0, s, size=len(X_noisy)), 0, None
        )

    eval_model = (
        joblib.load("medical_ai_model.pkl")
        if os.path.exists("medical_ai_model.pkl")
        else RandomForestClassifier(n_estimators=100, random_state=42).fit(
            X_train, y_train
        )
    )
    y_pred_noisy = eval_model.predict(X_noisy)
    acc_noisy = accuracy_score(y_test, y_pred_noisy) * 100
    print(f"Noisy Test Overall Accuracy: {acc_noisy:.2f}%")


if __name__ == "__main__":
    main()