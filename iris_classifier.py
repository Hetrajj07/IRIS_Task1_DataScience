import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('Iris.csv')

print("=" * 60)
print("IRIS FLOWER CLASSIFICATION - MACHINE LEARNING")
print("=" * 60)

# 1. Data Exploration
print("\n1. DATASET EXPLORATION")
print("-" * 60)
print(f"Dataset shape: {df.shape}")
print(f"\nColumn names and types:\n{df.dtypes}")
print(f"\nFirst few rows:\n{df.head()}")
print(f"\nDataset statistics:\n{df.describe()}")
print(f"\nSpecies distribution:\n{df['Species'].value_counts()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# 2. Data Preparation
print("\n2. DATA PREPARATION")
print("-" * 60)

# Separate features and target
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = df['Species']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures have been standardized (scaled)")

# 3. Model Training
print("\n3. MODEL TRAINING")
print("-" * 60)

# Train Random Forest classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
print("Random Forest Classifier trained successfully!")

# 4. Model Evaluation
print("\n4. MODEL EVALUATION")
print("-" * 60)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Detailed classification report
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 5. Feature Importance
print("\n5. FEATURE IMPORTANCE")
print("-" * 60)
feature_names = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
importances = model.feature_importances_
for name, importance in zip(feature_names, importances):
    print(f"{name:20s}: {importance:.4f}")

# 6. Sample Predictions
print("\n6. SAMPLE PREDICTIONS")
print("-" * 60)
sample_indices = [0, 1, 2, 3, 4]
for idx in sample_indices:
    sample = X_test_scaled[idx:idx+1]
    actual = y_test.iloc[idx]
    predicted = model.predict(sample)[0]
    confidence = model.predict_proba(sample)[0].max()
    print(f"Sample {idx+1}: Actual={actual:20s} Predicted={predicted:20s} Confidence={confidence:.2%}")

# 7. Save the model
print("\n7. SAVING MODEL")
print("-" * 60)
import joblib
joblib.dump(model, 'iris_model.pkl')
joblib.dump(scaler, 'iris_scaler.pkl')
print("Model and scaler saved successfully!")

# 8. Visualizations
print("\n8. GENERATING VISUALIZATIONS")
print("-" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Confusion Matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
axes[0, 0].set_title('Confusion Matrix')
axes[0, 0].set_ylabel('True Label')
axes[0, 0].set_xlabel('Predicted Label')

# Feature Importance
axes[0, 1].barh(feature_names, importances, color='steelblue')
axes[0, 1].set_title('Feature Importance')
axes[0, 1].set_xlabel('Importance')

# Accuracy comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
axes[1, 0].bar(metrics, values, color=colors)
axes[1, 0].set_title('Performance Metrics')
axes[1, 0].set_ylim([0, 1])
axes[1, 0].set_ylabel('Score')
for i, v in enumerate(values):
    axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

# Species distribution
species_counts = df['Species'].value_counts()
axes[1, 1].pie(species_counts, labels=species_counts.index, autopct='%1.1f%%', startangle=90)
axes[1, 1].set_title('Dataset Species Distribution')

plt.tight_layout()
plt.savefig('iris_classification_results.png', dpi=300, bbox_inches='tight')
print("Visualization saved as 'iris_classification_results.png'")

print("\n" + "=" * 60)
print("TASK COMPLETED SUCCESSFULLY!")
print("=" * 60)
