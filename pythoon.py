# 🏠 House Price Prediction - Clean & Improved Version
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import joblib

# ----------------------------
# 1️⃣ Load and Inspect Data
# ----------------------------
df = pd.read_csv(r'C:\Users\USER\Documents\python-projects\House_price_predictor_fullfledge_project\output.csv')
print("✅ Data Loaded Successfully")
print("Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# ----------------------------
# 2️⃣ Data Cleaning
# ----------------------------
# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill missing numeric columns with median
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Fill missing categorical columns with mode
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# ----------------------------
# 3️⃣ Remove Outliers (optional but helps)
# ----------------------------
df = df[df['price'] < df['price'].quantile(0.99)]  # remove top 1% expensive houses

# ----------------------------
# 4️⃣ Fix Skewness in Target (price)
# ----------------------------
df['price'] = np.log1p(df['price'])  # makes price more normal

# ----------------------------
# 5️⃣ Feature Selection
# ----------------------------
corr = df.corr(numeric_only=True)['price'].sort_values(ascending=False)
print("\nTop correlated features with price:\n", corr.head(10))

features = ['sqft_living', 'sqft_above', 'floors', 'yr_built', 'sqft_basement']
X = df[features]
y = df['price']

# ----------------------------
# 6️⃣ Split Data
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# 7️⃣ Scale Features
# ----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------
# 8️⃣ Train Model (try Linear + RandomForest)
# ----------------------------
# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest Regressor (better for non-linear data)
rf = RandomForestRegressor(n_estimators=150, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# ----------------------------
# 9️⃣ Evaluate Models
# ----------------------------
def evaluate_model(name, y_test, y_pred):
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n📊 {name} Performance:")
    print(f"MAE: {mae:.3f}")
    print(f"MSE: {mse:.3f}")
    print(f"R2 Score: {r2:.3f}")

evaluate_model("Linear Regression", y_test, y_pred_lr)
evaluate_model("Random Forest", y_test, y_pred_rf)

# ----------------------------
# 🔟 Visualize Predictions
# ----------------------------
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred_rf, alpha=0.6)
plt.xlabel("Actual Prices (log)")
plt.ylabel("Predicted Prices (log)")
plt.title("Actual vs Predicted Prices (Random Forest)")
plt.show()

# ----------------------------
# 💾 Save Best Model and Scaler
# ----------------------------
joblib.dump(rf, 'best_house_price_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n✅ Model training complete and saved successfully!")
