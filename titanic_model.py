import pandas as pd
import numpy as np
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.exceptions import UndefinedMetricWarning

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# Load dataset
df = pd.read_csv("train.csv")

# Drop rows with missing critical values
df.dropna(subset=['Age', 'Fare', 'Embarked'], inplace=True)

# Create new features
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['FarePerPerson'] = df['Fare'] / df['FamilySize']

# Encode categorical columns
le_sex = LabelEncoder()
df['Sex'] = le_sex.fit_transform(df['Sex'])  # male=1, female=0

le_embarked = LabelEncoder()
df['Embarked'] = le_embarked.fit_transform(df['Embarked'])  # S=2, C=0, Q=1

# Feature columns and target
features = ['Sex', 'Age', 'FarePerPerson', 'FamilySize', 'Pclass']
target = 'Embarked'

X = df[features]
y = df[target]

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_val)

# Evaluation
acc = accuracy_score(y_val, y_pred)
print(f"✅ Model trained to predict Embarked category")
print("✅ Accuracy: {:.4f}".format(acc))
print("\nClassification Report:\n", classification_report(y_val, y_pred, target_names=le_embarked.classes_))

# Prepare a submission CSV (fake PassengerId + prediction for demo)
submission = pd.DataFrame({
    "PassengerId": range(1, len(y_pred) + 1),
    "PredictedEmbarked": le_embarked.inverse_transform(y_pred)
})
submission.to_csv("submission.csv", index=False)
print("✅ submission.csv created successfully!")
