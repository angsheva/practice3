# train_model.py
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn

# 1. Загружаем данные
iris = load_iris()
X = iris.data
y = iris.target

# 2. Делим на обучающую и тестовую выборку
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Настраиваем MLflow
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Iris_Experiment")

# 4. Начинаем запуск MLflow
with mlflow.start_run():
    # Параметры модели
    n_estimators = 100
    max_depth = 5

    # 5. Создаем и обучаем модель
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)

    # 6. Делаем предсказания и считаем метрики
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    # 7. Логируем параметры и метрики в MLflow
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)

    # 8. Логируем саму модель
    mlflow.sklearn.log_model(model, "iris_rf_model")

    print(f"Модель обучена и сохранена! Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
