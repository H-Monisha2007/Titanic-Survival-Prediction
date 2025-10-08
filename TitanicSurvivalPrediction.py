# TITANIC SURVIVAL PREDICTION (Without scikit-learn)
# Using: numpy, pandas, matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Step 1: Load the dataset
data = pd.read_csv("Titanic-Dataset.csv") # Make sure 'Titanic-Dataset.csv' is in the same folder
print("First 5 rows of dataset:")
print(data.head())

# Step 2: Check for missing values
print("\nMissing values in each column:")
print(data.isnull().sum())

# Step 3: Handle missing values
data.loc[:, 'Age']=data['Age'].fillna(data['Age'].mean())
data.loc[:, 'Embarked'].fillna(data['Embarked'].mode()[0])

# Step 4: Convert categorical columns to numeric
data['Sex'] = data['Sex'].replace({'male': 0, 'female': 1})
data['Embarked'] =data['Embarked'].replace({'S':0,'C':1,'Q':2})

# Step 5: Basic data analysis
print("\nAverage age of survivors:", data[data['Survived'] == 1]['Age'].mean())
print("Average age of non-survivors:", data[data['Survived'] == 0]['Age'].mean())

# Step 6: Simple rule-based prediction
# Rule: If female, more chance to survive
# If male and younger than 10, maybe survived
# Otherwise, not survived
def predict_survival(row):
    if row['Sex'] == 1: # Female
        return 1
    elif row['Sex'] == 0 and row['Age'] < 10:
        return 1
    else:
        return 0

data['Predicted'] = data.apply(predict_survival, axis=1)

# Step 7: Calculate accuracy manually
correct = np.sum(data['Survived'] == data['Predicted'])
total = len(data)
accuracy = correct / total * 100

print("\nTotal Passengers:", total)
print("Correct Predictions:", correct)
print("Model Accuracy (Rule-Based):", round(accuracy, 2), "%")

# Step 8: Visualization

# 1️⃣ Gender vs Survival
plt.figure(figsize=(6,4))
plt.bar(data['Sex'], data['Survived'])
plt.xlabel('Sex (0 = Male, 1 = Female)')
plt.ylabel('Survived (1 = Yes, 0 = No)')
plt.title('Survival based on Gender')
plt.show()

# 2️⃣ Class vs Survival
plt.figure(figsize=(6,4))
plt.bar(data['Pclass'], data['Survived'])
plt.xlabel('Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)')
plt.ylabel('Survived (1 = Yes, 0 = No)')
plt.title('Survival based on Class')
plt.show()
