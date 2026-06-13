import joblib
import numpy as np
import pandas as pd


def load_model_assets():
    """Load the trained iris model and scaler from disk."""
    model = joblib.load('iris_model.pkl')
    scaler = joblib.load('iris_scaler.pkl')
    return model, scaler


def predict_iris(sepal_length, sepal_width, petal_length, petal_width, model=None, scaler=None):
    """
    Predict iris species from measurements.
    
    Parameters:
    - sepal_length: Sepal length in cm
    - sepal_width: Sepal width in cm
    - petal_length: Petal length in cm
    - petal_width: Petal width in cm
    
    Returns:
    - predicted_species: The predicted iris species
    - confidence: Confidence score (0-1)
    """
    if model is None or scaler is None:
        model, scaler = load_model_assets()

    # Create feature array
    features = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'],
    )
    
    # Scale the features
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)[0]
    confidence = model.predict_proba(features_scaled)[0].max()
    
    # Get all probabilities
    probabilities = model.predict_proba(features_scaled)[0]
    classes = model.classes_
    
    return {
        'predicted_species': prediction,
        'confidence': confidence,
        'all_probabilities': {class_: prob for class_, prob in zip(classes, probabilities)}
    }

if __name__ == '__main__':
    model, scaler = load_model_assets()

    print("=" * 70)
    print("IRIS SPECIES PREDICTION - USING TRAINED MODEL")
    print("=" * 70)

    test_samples = [
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2, "actual": "Iris-setosa"},
        {"sepal_length": 7.0, "sepal_width": 3.2, "petal_length": 4.7, "petal_width": 1.4, "actual": "Iris-versicolor"},
        {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5, "actual": "Iris-virginica"},
    ]

    for i, sample in enumerate(test_samples, 1):
        result = predict_iris(
            sample['sepal_length'],
            sample['sepal_width'],
            sample['petal_length'],
            sample['petal_width'],
            model=model,
            scaler=scaler,
        )

        print(f"\nSample {i}:")
        print(f"  Measurements:")
        print(f"    - Sepal Length: {sample['sepal_length']} cm")
        print(f"    - Sepal Width:  {sample['sepal_width']} cm")
        print(f"    - Petal Length: {sample['petal_length']} cm")
        print(f"    - Petal Width:  {sample['petal_width']} cm")
        print(f"  Prediction: {result['predicted_species']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Actual:     {sample['actual']}")
        print(f"  All Probabilities:")
        for species, prob in result['all_probabilities'].items():
            print(f"    - {species:20s}: {prob:.4f}")

    print("\n" + "=" * 70)
