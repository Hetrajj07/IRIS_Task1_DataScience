# Iris Flower Classification - Machine Learning Solution

## 📋 Project Overview

This project implements a machine learning solution to classify iris flowers into three species based on their measurements:
- **Iris-setosa**
- **Iris-versicolor**
- **Iris-virginica**

The model is trained on the classic Iris dataset (150 samples) using a Random Forest Classifier, achieving **90% accuracy**.

---

## 📊 Dataset Information

**Source**: Iris.csv (150 records)

**Features** (4 input measurements in cm):
1. **SepalLengthCm** - Length of the sepal
2. **SepalWidthCm** - Width of the sepal
3. **PetalLengthCm** - Length of the petal
4. **PetalWidthCm** - Width of the petal

**Target**: Species (3 classes, 50 samples each)

**Data Quality**:
- No missing values
- Balanced dataset (50 samples per class)
- Properly scaled features

---

## 🏗️ Model Architecture

**Algorithm**: Random Forest Classifier
- **Number of trees**: 100
- **Random state**: 42 (for reproducibility)

**Data Split**:
- Training: 120 samples (80%)
- Testing: 30 samples (20%)
- Stratified split to maintain class distribution

**Preprocessing**:
- StandardScaler applied to all features (mean=0, std=1)

---

## 📈 Model Performance

### Overall Metrics
| Metric | Score |
|--------|-------|
| **Accuracy** | 90.00% |
| **Precision** | 0.9024 |
| **Recall** | 0.9000 |
| **F1-Score** | 0.8997 |

### Per-Class Performance
```
                 precision    recall  f1-score   support
    Iris-setosa       1.00      1.00      1.00        10
Iris-versicolor       0.82      0.90      0.86        10
 Iris-virginica       0.89      0.80      0.84        10
```

### Confusion Matrix
```
              Predicted
            S  V  Vi
        S [[10  0  0]
Actual  V  [ 0  9  1]
        Vi [ 0  2  8]]
```

### Feature Importance
| Feature | Importance |
|---------|------------|
| PetalWidthCm | 43.72% |
| PetalLengthCm | 43.15% |
| SepalLengthCm | 11.63% |
| SepalWidthCm | 1.50% |

**Key Insight**: Petal measurements are much more important for classification than sepal measurements.

---

## 📁 Project Files

### Main Files
1. **iris_classifier.py** - Main training script
   - Loads and explores the dataset
   - Trains the Random Forest model
   - Evaluates performance with multiple metrics
   - Generates visualizations
   - Saves trained model and scaler

2. **predict_iris.py** - Prediction script
   - Uses the trained model to classify new iris samples
   - Shows confidence scores and probabilities
   - Includes example predictions

4. **iris_dashboard.py** - Streamlit dashboard
   - Interactive prediction sliders
   - Dataset overview and summary metrics
   - Confusion matrix, feature importance, and pairplot visualizations

3. **Iris.csv** - Original dataset

### Generated Files
1. **iris_model.pkl** - Trained Random Forest model (164 KB)
2. **iris_scaler.pkl** - StandardScaler for feature normalization (1.1 KB)
3. **iris_classification_results.png** - Visualization dashboard

---

## 🚀 Usage

### 1. Train the Model
```bash
python iris_classifier.py
```

This will:
- Load and analyze the dataset
- Train the Random Forest classifier
- Display performance metrics and confusion matrix
- Generate visualizations
- Save the model and scaler

### 2. Make Predictions
```bash
python predict_iris.py
```

### 3. Launch the Dashboard
```bash
streamlit run iris_dashboard.py
```

For deployment-friendly sharing, you can also run:
```bash
streamlit run streamlit_app.py
```

The dashboard includes:
- Dataset overview and class balance
- Live prediction controls
- Confidence/probability breakdown
- Confusion matrix and feature importance
- Pairplot for feature relationships

### 4. Share with others
If you want a public link, deploy the project to Streamlit Community Cloud and point it at `streamlit_app.py`.

### 5. Custom Predictions (Python)
```python
from predict_iris import predict_iris

result = predict_iris(
    sepal_length=6.3,
    sepal_width=3.3,
    petal_length=6.0,
    petal_width=2.5
)

print(f"Predicted Species: {result['predicted_species']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"All Probabilities: {result['all_probabilities']}")
```

---

## 📊 Visualizations

The `iris_classification_results.png` includes:
1. **Confusion Matrix** - Heatmap of prediction accuracy
2. **Feature Importance** - Bar chart showing contribution of each feature
3. **Performance Metrics** - Accuracy, Precision, Recall, F1-Score
4. **Species Distribution** - Pie chart of dataset composition

You can now explore these ideas interactively in the dashboard instead of only looking at the static image.

---

## 🛠️ Dependencies

```
pandas          - Data manipulation
numpy           - Numerical computations
scikit-learn    - Machine learning models and metrics
matplotlib      - Visualization
seaborn         - Statistical visualization
joblib          - Model serialization
streamlit       - Interactive dashboard
```

**Install all dependencies**:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit
```

---

## 💡 Key Findings

1. **Model Accuracy**: 90% accuracy on test data (27/30 correct predictions)

2. **Species Separability**:
   - **Iris-setosa**: Perfect classification (100% recall and precision)
   - **Iris-versicolor & virginica**: Some confusion (90% recall for versicolor, 80% for virginica)

3. **Most Discriminative Features**: 
   - Petal measurements (especially petal width and length)
   - Account for 86.87% of feature importance

4. **Dataset Balance**: All three species equally represented (50 samples each)

---

## 🔄 Model Improvement Opportunities

1. **Hyperparameter Tuning**: Use GridSearchCV to optimize Random Forest parameters
2. **Alternative Algorithms**: Try SVM, KNN, or Gradient Boosting for comparison
3. **Cross-Validation**: Implement k-fold cross-validation for robust evaluation
4. **Feature Engineering**: Create interaction features (e.g., sepal_area = length × width)
5. **Class Imbalance**: If adding real-world data, address potential imbalance

---

## 📝 Notes

- The model is deterministic (random_state=42) for reproducibility
- Feature standardization is crucial for this dataset
- The model generalizes well with 90% accuracy on unseen test data
- Petal measurements are the primary discriminators for iris species

---

## ✅ Task Completion Checklist

- ✅ Load and explore Iris.csv dataset
- ✅ Implement machine learning classification model
- ✅ Train Random Forest classifier on iris measurements
- ✅ Achieve 90% accuracy on test set
- ✅ Generate comprehensive performance metrics
- ✅ Create confusion matrix and classification report
- ✅ Calculate and display feature importance
- ✅ Generate visualizations (confusion matrix, metrics, importance)
- ✅ Save trained model for future use
- ✅ Create prediction script for new iris samples
- ✅ Document the complete solution

---

**Project Status**: ✅ **COMPLETE**

All requirements for iris flower classification have been fulfilled!
