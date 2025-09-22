import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import os

data = pd.read_csv("parkinsons.data", sep=',')

print("Первые строки датасета:")
print(data.head())
print("\nКолонки:", data.columns)

X = data.drop(columns=['name', 'status'])
y = data['status']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nТочность модели: {accuracy * 100:.2f}%")
print("\nМатрица ошибок:")
print(cm)

sample = X_test[:5]
sample_pred = model.predict(sample)
print("\nПримеры предсказаний (5 первых объектов тестовой выборки):", sample_pred)

input("\nНажми Enter для выхода...")
