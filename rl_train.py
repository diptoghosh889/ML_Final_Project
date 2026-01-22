import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression


from sklearn.model_selection import cross_val_score

from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import GridSearchCV

from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score



df = pd.read_csv('insurance.csv')
print(df)


# Handling missing value

print("Check Missing Values")
df.isnull().sum()

df['bmi'] = df['bmi'].fillna(df['bmi'].median())

print(df.isnull().sum())
df

# Encoding Categorical

le = LabelEncoder()

# Encode categorical columns
df['sex'] = le.fit_transform(df['sex'])        # male=1, female=0
df['smoker'] = le.fit_transform(df['smoker'])  # yes=1, no=0
df['region'] = le.fit_transform(df['region'])  # region categorical to numbers

df.head()


# Feature Scaling

scaler = StandardScaler()
numeric_features = ['age', 'bmi', 'children', 'charges']

# Scale numeric features
df[numeric_features] = scaler.fit_transform(df[numeric_features])

df.head()


# Feature Engineering

# New feature
df['age_bmi'] = df['age'] * df['bmi']

df.head()



# Outlier Detection

# IQR
Q1 = df['charges'].quantile(0.25)
Q3 = df['charges'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df['charges'] < Q1 - 1.5*IQR) | (df['charges'] > Q3 + 1.5*IQR)]
print("Number of outliers:", 139)



# Separate features and target
X = df.drop("charges", axis=1)
y = df["charges"]

# Define column
numeric_features = ['age', 'bmi', 'children']
categorical_features = ['sex', 'smoker', 'region']

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['age', 'bmi', 'children']),
        ('cat', OneHotEncoder(handle_unknown="ignore"),
         ['sex', 'smoker', 'region'])
    ]
)


# Pipeline Create
pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', LinearRegression())
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train pipeline
pipeline.fit(X_train, y_train)


# Linear Regression model
model = LinearRegression()

# Train model using training data
model.fit(X_train, y_train)




pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', LinearRegression())
])


cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='neg_mean_squared_error')


cv_rmse = np.sqrt(-cv_scores)

print("Cross-Validation RMSE scores:", cv_rmse)
print("Average RMSE:", cv_rmse.mean())
print("Standard Deviation:", cv_rmse.std())



pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', LinearRegression())
])

param_grid = {
    'model__fit_intercept': [True, False],
    'model__positive': [True, False]
}


grid_search = GridSearchCV(estimator=pipeline,param_grid=param_grid,cv=5,scoring='r2',verbose=1)


grid_search.fit(X, y)

print("Best Parameters:", grid_search.best_params_)
print("Best R2 Score:", grid_search.best_score_)



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

final_model = grid_search.best_estimator_
final_model.fit(X_train, y_train)

y_pred = final_model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)


print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")


# Save model

with open("Insurance_lr_pipeline.pkl", "wb") as f:
    pickle.dump(final_model, f)

print("✅ Linear Regression pipeline saved as student_lr_pipeline.pkl")