Daily Demand Forecasting – Linear Regression Model & Tkinter App
This project builds a machine learning model to predict daily total
 orders based on several operational features.
The workflow includes dataset cleaning, outlier removal, feature scaling, model training, evaluation, and finally a graphical interface for making predictions.
 Dataset Description
The dataset contains daily operational information such as:
Week of the month
Day of the week
Non-urgent orders
Urgent orders
Order types (A, B, C)
Fiscal sector orders
Traffic controller orders
Banking orders
Target (Total orders)
The goal is to predict the “Target (Total orders)” based on the input features.
 1. Data Cleaning & Outlier Removal
The dataset contained several extreme values.
Outliers were removed using the IQR (Interquartile Range) method for:
Non-urgent order
Urgent order
Order type A
Order type B
Order type C
Fiscal sector orders
Banking orders (1, 2, 3)
Target (Total orders)
After removing outliers, the dataset was reduced from 60 rows to 32 clean rows.
 2. Feature/Target Split
The target variable:
Target (Total orders) 
All other columns were used as features.
X = df.drop('Target (Total orders)', axis=1) y = df['Target (Total orders)'] 
 3. Train/Test Split
The dataset was divided into:
80% training data
20% testing data
A fixed random_state=42 was used to maintain reproducibility.
 4. Feature Scaling
Since the inputs have different numerical ranges, StandardScaler was applied:
from sklearn.preprocessing import StandardScaler scaler = StandardScaler() X_train_scaled = scaler.fit_transform(X_train) X_test_scaled = scaler.transform(X_test) 
The scaler is saved and later used in the Tkinter app.
 5. Model Training – Linear Regression
A simple Linear Regression model was trained:
from sklearn.linear_model import LinearRegression model = LinearRegression() model.fit(X_train_scaled, y_train) 
 6. Model Evaluation
The model produced extremely low error values:
MSE ≈ 10⁻²⁶
RMSE ≈ 10⁻¹³
These values are effectively zero, meaning the model fits the clean dataset almost perfectly.
This happens because the features have a direct linear relationship with the target.
 7. Saving the Model
The trained model and the scaler were saved using joblib:
import joblib joblib.dump(model, 'final_model.pkl') joblib.dump(scaler, 'scaler.pkl') 
These files are loaded later in the graphical interface.
 8. Tkinter GUI for Predictions
A simple user interface was developed with Tkinter.
The user enters the following fields:
Non-urgent order
Urgent order
Order type A
Order type B
Order type C
When the Predict button is pressed:
Inputs are read from the text fields
A DataFrame with the exact same column names as the training set is created
The data is scaled using the loaded StandardScaler
The model predicts the total daily orders
The result is shown in a message box
Example of the output:
Predicted Total Orders: 245.72 
 Result
The project includes:
 Cleaned and preprocessed dataset.
 Linear Regression model with near-zero error.
 Model and scaler saved for deployment.
 Full Tkinter application for real-time predictions.
This makes the tool suitable for quick operational forecasting based on manually entered order data.

