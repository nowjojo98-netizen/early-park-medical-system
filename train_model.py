import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("جاري قراءة ملف البيانات الحقيقي dataset.csv...")
df = pd.read_csv('dataset.csv')

# 1. الأعمدة الفعالية الموجودة في ملف بياناتك الحقيقي
feature_cols = ['heart_rate_bpm', 'tremor_dom_freq_hz', 'tremor_magnitude_rms_g', 'emg_rms_uv']

# 2. تحويل أنواع الرعشة والتشخيصات إلى أرقام
label_mapping = {
    'No_Tremor': 0,                 # لا توجد رعشة (حالة طبيعية)
    'Rest_Tremor': 1,               # رعشة الراحة (اشتباه مرض باركنسون)
    'Postural_Kinetic_Tremor': 2    # رعشة حركية / وضعية
}

X = df[feature_cols]
y = df['tremor_type'].map(label_mapping)

# 3. تقسيم البيانات (80% للتدريب - 20% للاختبار)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("جاري تدريب نموذج الذكاء الاصطناعي على 2000 عينة...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. التقييم وحساب الدقة
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100

print(f"\n✅ تم التدريب بنجاح! دقة الذكاء الاصطناعي على ملفك هي: {acc:.2f}%")

# 5. حفظ النموذج المدرب
joblib.dump(model, 'medical_ai_model.pkl')
print("✅ تم حفظ عقل الذكاء الاصطناعي في الملف: medical_ai_model.pkl")