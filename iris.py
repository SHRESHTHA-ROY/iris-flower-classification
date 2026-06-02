import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load dataset from CSV file
file_path = r"C:\Users\SHRESHTHA ROY\OneDrive\Desktop\Irish-Flower-Classification\Iris.csv"
df = pd.read_csv(file_path)

# Step 2: Show first 5 rows (to understand data)
print("First 5 rows of dataset:")
print(df.head())

# Step 3: Check column names
print("\nColumns in dataset:")
print(df.columns)

# Step 4: Remove unnecessary column (usually 'Id')
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

# Step 5: Split features and target
# Last column is usually Species
X = df.drop('Species', axis=1)
y = df['Species']

# Step 6: Convert text labels into numbers
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)

# Step 7: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Create model
model = KNeighborsClassifier(n_neighbors=3)

# Step 9: Train model
model.fit(X_train, y_train)

# Step 10: Predict
y_pred = model.predict(X_test)

# Step 11: Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n🌸 Iris Flower Classification Result")
print("Accuracy:", accuracy)