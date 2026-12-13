import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("dataset/housing.csv")

# Select features
features = ["GrLivArea","BedroomAbvGr","FullBath","GarageCars","YearBuilt"]
X = df[features]
y = df["SalePrice"]

# Split data
X_train, X_test, y_train = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))

print("✅ Model trained & saved successfully!")
