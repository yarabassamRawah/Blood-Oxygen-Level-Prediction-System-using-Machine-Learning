import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df1 = pd.read_csv(r"D:\python\spo2_hr_log.csv")
df2 = pd.read_csv(r"D:\python\synthetic_spo2_hr_1000.csv")

print("=== معلومات البيانات ===")
print(f"df1 الشكل: {df1.shape}, الأعمدة: {df1.columns.tolist()}")
print(f"df2 الشكل: {df2.shape}, الأعمدة: {df2.columns.tolist()}")

data = pd.concat([df1, df2], ignore_index=True)
print(f"\nبعد الدمج - الشكل: {data.shape}")


print(f"\n=== قبل التنظيف ===")
print(f"عدد الصفوف: {len(data)}")
print(f"القيم الفارغة:\n{data.isnull().sum()}")

data = data.dropna() # إزالة الصفوف الفارغة

print(f"\n=== بعد التنظيف ===")
print(f"عدد الصفوف: {len(data)}")


if 'Timestamp' in data.columns:
data['Timestamp'] = pd.to_datetime(data['Timestamp'])
data['Timestamp_sec'] = (data['Timestamp'] - data['Timestamp'].min()).dt.total_seconds()
print(f"\nتم إضافة عمود الوقت بالثواني")

استخدم الأعمدة الصحيحة من بياناتك

X_columns = ['Heart Rate (BPM)']
y_column = 'SpO2 (%)'

إذا أردت إضافة الوقت كمدخل إضافي

if 'Timestamp_sec' in data.columns:
X_columns.append('Timestamp_sec')

X = data[X_columns]
y = data[y_column]

print(f"\n=== المدخلات والمخرجات ===")
print(f"المدخلات (X): {X_columns}")
print(f"المخرجات (y): {y_column}")
print(f"شكل X: {X.shape}, شكل y: {y.shape}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

print(f"\n=== بعد التقسيم ===")
print(f"تدريب - X: {X_train.shape}, y: {y_train.shape}")
print(f"اختبار - X: {X_test.shape}, y: {y_test.shape}")



scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nتم تطبيع البيانات")

model = MLPRegressor(
hidden_layer_sizes=(100, 50), # زيادة عدد الخلايا
activation='relu',
solver='adam',
max_iter=1000, # زيادة عدد التكرارات
random_state=42,
early_stopping=True, # إيقاف مبكر لمنع overfitting
validation_fraction=0.1
)

print("\nجاري تدريب النموذج...")
model.fit(X_train_scaled, y_train)

print("تم تدريب النموذج بنجاح!")



y_pred = model.predict(X_test_scaled)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\n=== نتائج النموذج ===")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
plt.xlabel('القيم الحقيقية SpO₂ (%)')
plt.ylabel('القيم المتوقعة SpO₂ (%)')
plt.title('الحقيقية vs المتوقعة')
plt.grid(True, alpha=0.3)



plt.subplot(1, 3, 2)
errors = y_test - y_pred
plt.hist(errors, bins=30, alpha=0.7, color='green')
plt.xlabel('الخطأ')
plt.ylabel('التكرار')
plt.title('توزيع الأخطاء')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(y_test.values[:50], label='حقيقي', marker='o')
plt.plot(y_pred[:50], label='متوقع', marker='x')
plt.xlabel('العينة')
plt.ylabel('SpO₂ (%)')
plt.title('مقارنة القيم (أول 50 عينة)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


print(f"\n=== أول 15 نتيجة مقارنة ===")
results = pd.DataFrame({
'الحقيقية': y_test.values[:15],
'المتوقعة': y_pred[:15],
'الخطأ': np.abs(y_test.values[:15] - y_pred[:15])
})
print(results.round(3))

print(f"\n=== تحليل إضافي ===")
print(f"نطاق SpO₂ الحقيقي: {y.min():.1f}% - {y.max():.1f}%")
print(f"متوسط SpO₂: {y.mean():.1f}%")
print(f"الانحراف المعياري: {y.std():.1f}%")

تحليل دقة النموذج بالنسبة لنطاق SpO₂ الطبيعي (95-100%)

normal_range = data[(data['SpO2 (%)'] >= 95) & (data['SpO2 (%)'] <= 100)]
if len(normal_range) > 0:
normal_accuracy = model.score(
scaler.transform(normal_range[X_columns]),
normal_range[y_column]
)
print(f"دقة النموذج في النطاق الطبيعي (95-100%): {normal_accuracy:.4f}")

print("\n✅ تم الانتهاء من التحليل بنجاح!")