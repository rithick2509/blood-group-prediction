import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv('blood_group_dataset.csv')

# Convert Gender
data['Gender'] = data['Gender'].map({'Female': 0, 'Male': 1})

# Convert Blood Group
label_map = {'A': 0, 'B': 1, 'AB': 2, 'O': 3}
data['Blood_Group'] = data['Blood_Group'].map(label_map)

X = data[['Age', 'Gender', 'Hemoglobin', 'RBC', 'WBC', 'Platelets']]
y = data['Blood_Group']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pickle.dump(model, open('model.pkl', 'wb'))

print('Model trained and saved as model.pkl')