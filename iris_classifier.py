# Iris Flower Classification using Machine Learning
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Load the iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the Random Forest classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Make predictions
y_pred = clf.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.4f}')
print(f'\nClassification Report:\n{classification_report(y_test, y_pred, target_names=iris.target_names)}')
print(f'\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}')

# Save the model
with open('iris_model.pkl', 'wb') as f:
      pickle.dump(clf, f)

print('\nModel saved as iris_model.pkl')

# Function to predict iris type
def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
      features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
      prediction = clf.predict(features)
      return iris.target_names[prediction[0]]

# Example prediction
print(f'\nExample Prediction: {predict_iris(5.1, 3.5, 1.4, 0.2)}')
