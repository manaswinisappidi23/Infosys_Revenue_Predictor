import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("quarterly_results.csv")

# Features and target
X = df[["Quarter"]]
y = df["Revenue"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("infosys_model.pkl", "wb"))

print("Model trained successfully!")