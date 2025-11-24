
from flask import Flask, request, jsonify
import mlflow.pyfunc
import numpy as np

app = Flask(__name__)

model = None

def load_model():
    global model
    try:
        model_name = "Iris_RF_Model"
        model_version = 1
        
        print("Загружаем модель из MLflow...")
        model = mlflow.pyfunc.load_model(
            model_uri=f"models:/{model_name}/{model_version}"
        )
        print("Модель успешно загружена!")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        raise e

@app.route('/')
def home():
 
    return {
        "message": "ML Service for Iris Classification",
        "version": "1.0",
        "endpoints": {
            "/predict": "POST - предсказание вида ириса",
            "/health": "GET - проверка здоровья сервиса"
        },
        "model_info": {
            "name": "Iris_RF_Model",
            "type": "Random Forest",
            "input_format": [5.1, 3.5, 1.4, 0.2]
        }
    }

@app.route('/health', methods=['GET'])
def health_check():
   
    if model is None:
        return jsonify({"status": "error", "message": "Model not loaded"}), 500
    
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "service": "running"
    })

@app.route('/predict', methods=['POST'])
def predict():
   
    try:
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500
        
        data = request.json
        
        if not data or 'features' not in data:
            return jsonify({"error": "No features provided"}), 400
        
        features = data['features']
        
        if not isinstance(features, list) or len(features) != 4:
            return jsonify({
                "error": "Features must be a list of 4 numbers",
                "example": [5.1, 3.5, 1.4, 0.2]
            }), 400
        
        prediction = model.predict([features])
        species_code = int(prediction[0])
        
        species_names = {
            0: 'Iris Setosa',
            1: 'Iris Versicolor', 
            2: 'Iris Virginica'
        }
        
        species_name = species_names.get(species_code, 'Unknown')
        
        return jsonify({
            "prediction": species_code,
            "species": species_name,
            "features_received": features,
            "confidence": "high" 
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    try:
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500
        
        data = request.json
        
        if not data or 'features_list' not in data:
            return jsonify({"error": "No features_list provided"}), 400
        
        features_list = data['features_list']
        
        if not isinstance(features_list, list):
            return jsonify({"error": "features_list must be a list"}), 400
        
        predictions = model.predict(features_list)
        
        species_names = {
            0: 'Iris Setosa',
            1: 'Iris Versicolor', 
            2: 'Iris Virginica'
        }
        
        results = []
        for i, (features, pred) in enumerate(zip(features_list, predictions)):
            results.append({
                "id": i,
                "features": features,
                "prediction": int(pred),
                "species": species_names.get(int(pred), 'Unknown')
            })
        
        return jsonify({
            "count": len(results),
            "predictions": results
        })
        
    except Exception as e:
        return jsonify({"error": f"Batch prediction failed: {str(e)}"}), 500

if __name__ == '__main__':
    load_model()
    print("Flask сервис запускается...")
    print("📚 Доступные endpoints:")
    print("   GET  /          - информация о сервисе")
    print("   GET  /health    - проверка здоровья")
    print("   POST /predict   - предсказание для одного цветка")
    print("   POST /batch_predict - предсказание для нескольких цветков")
    app.run(host='0.0.0.0', port=5000, debug=True)
