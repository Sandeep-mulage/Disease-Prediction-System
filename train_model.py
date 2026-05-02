# Import libraries
import pandas as pd
import os
import pickle

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# Step 1: Load Dataset
data = pd.read_csv('dataset/disease_data.csv')

# Step 2: Separate Features and Target
X = data.drop('disease', axis=1)  # input
y = data['disease']               # output

# Step 3: Split Data (Train + Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Define Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Support Vector Machine": SVC(),
    "Random Forest": RandomForestClassifier()
}

best_model = None
best_accuracy = 0

# Step 5: Train & Compare Models
for name, model in models.items():
    model.fit(X_train, y_train)  # training
    
    predictions = model.predict(X_test)  # testing
    accuracy = accuracy_score(y_test, predictions)

    print(f"{name} Accuracy: {accuracy}")

    # Save best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# Step 6: Create model folder
os.makedirs('model', exist_ok=True)

# Step 7: Save Model
pickle.dump(best_model, open('model/model.pkl', 'wb'))

print("✅ Best model saved successfully!")