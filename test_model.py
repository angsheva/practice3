
import mlflow.pyfunc
import numpy as np

model_name = "Iris_RF_Model"
model_version = 1

model = mlflow.pyfunc.load_model(
    model_uri=f"models:/{model_name}/{model_version}"
)

print("Модель успешно загружена")
new_flowers = [
    [5.1, 3.5, 1.4, 0.2],  
    [6.7, 3.0, 5.2, 2.3], 
    [5.9, 3.0, 4.2, 1.5]  
]
predictions = model.predict(new_flowers)
species_names = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}

print("\nРезультаты предсказаний:")
for i, flower in enumerate(new_flowers):
    species_code = predictions[i]
    species_name = species_names[species_code]
    print(f"Цветок {i+1}: {flower} → {species_name} ({species_code})")
