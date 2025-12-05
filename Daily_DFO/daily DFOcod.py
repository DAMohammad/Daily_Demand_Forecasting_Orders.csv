import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import missingno as msm
import seaborn as sns
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox

# #
DFO = pd.read_csv('../Database_Regressions/Daily_Demand_Forecasting_Orders.csv', sep=';')


# print(DFO.columns)
# print(DFO.head().to_string())
# # print(DFO.shape)
# print(DFO.to_string())
# # print(DFO.info())
# # print(DFO.isna().sum())
#
# # msm.matrix(DFO)
# # plt.show()
#
# # for col in DFO.select_dtypes(include='number').columns:
# #     Q1 = DFO[col].quantile(0.25)
# #     Q3 = DFO[col].quantile(0.75)
# #     IQR = Q3 - Q1
# #
# #     lower_bound = Q1 - 1.5 * IQR
# #     upper_bound = Q3 + 1.5 * IQR
# #
# #     outliers = DFO[(DFO[col] < lower_bound) | (DFO[col] > upper_bound)]
# #
# #     print(f'column:{col}')
# #     print(f'Lower={lower_bound}')
# #     print(f'Upper={upper_bound}')
# #     print(f'Outlier_data_count={len(outliers)}')
# #
# #     if len(outliers) == 0:
# #         print('No Outlier')
# #
# #         print('-' * 40)
#
#
#
#
def remove_outlier(df, column):
    Q1 = DFO[column].quantile(0.25)
    Q3 = DFO[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return (DFO[(DFO[column] >= lower_bound) & (DFO[column] <= upper_bound)])


for column in ['Non-urgent order', 'Urgent order', 'Order type A', 'Order type B', 'Order type C',
               'Fiscal sector orders', 'Banking orders (1)',
               'Banking orders (2)', 'Banking orders (3)', 'Target (Total orders)']:
    DFO = remove_outlier(DFO, column)
#
# #
features=['Non-urgent order','Urgent order','Order type A','Order type B','Order type C']
x =DFO[features]
y = DFO['Target (Total orders)']

#
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
#
# print(len(x_train))
# print(len(x_test))
#
scaler = StandardScaler()
X_train_Scaled = scaler.fit_transform(x_train)
X_test_Scaled = scaler.transform(x_test)
#
#
lr_model = LinearRegression()
lr_model.fit(X_train_Scaled, y_train)
#
y_pred = lr_model.predict(X_test_Scaled)
# print(len(y_pred))
# print(len(y_test))
MAE = mean_absolute_error(y_test, y_pred)
MSE = mean_squared_error(y_test, y_pred)
RMSE = np.sqrt(MSE)
#
#
# print(f'MSE:{MSE}')
# print(f'RMSE:{RMSE}')
# print('mean_Target (Total orders):',DFO['Target (Total orders)'].mean())


# sns.histplot(data=DFO,x='Target (Total orders)',bins=20)
# plt.show()

# print(DFO['Target (Total orders)'].skew())

final_model = LinearRegression()

final_model.fit(x.values, y)
y_hat = final_model.predict(x.values)
# print(y_hat)

# joblib.dump(final_model,'Liner_Regression.Daily DFO.joblib')
# joblib.dump(scaler,'scaler.DFO.joblib')

Load_final_model = joblib.load('Liner_Regression.Daily DFO.joblib')
Load_scaler = joblib.load('scaler.DFO.joblib')


def predict_total_orders():
    try:
        non_urgent = float(entry_non_urgent.get())
        urgent = float(entry_urgent.get())
        order_A = float(entry_Order_A.get())
        order_B = float(entry_Order_B.get())
        order_c = float(entry_Order_c.get())

        input_df = pd.DataFrame([[non_urgent, urgent, order_A, order_B, order_c]],
                                columns=['Non-urgent order', 'Urgent order', 'Order type A',
                                         'Order type B', 'Order type C'])
        input_scaler = scaler.transform(input_df)

        pred = final_model.predict(input_scaler)

        messagebox.showinfo("prediction",f'predict TotalOrders:{pred[0]:.2f}')
        print('perd:',pred)
    except Exception as e:
        messagebox.showerror('Error', str(e))

# features=['Non-urgent order','Urgent order','Order type A','Order type B','Order type C']
root = tk.Tk()
root.geometry('300x450')
root.title('Daily Demand Forecasting')

tk.Label(root, text='Non-urgent order').grid(row=0, column=0, padx=10, pady=10)
entry_non_urgent = ttk.Entry(root)
entry_non_urgent.grid(row=0, column=1)

tk.Label(root, text='Urgent order').grid(row=1, column=0, padx=10, pady=10)
entry_urgent = ttk.Entry(root)
entry_urgent.grid(row=1, column=1, padx=10, pady=10)

tk.Label(root, text='Order type A').grid(row=2, column=0, padx=10, pady=10)
entry_Order_A = ttk.Entry(root)
entry_Order_A.grid(row=2, column=1, padx=10, pady=10)

tk.Label(root, text='Order type B').grid(row=3, column=0, padx=10, pady=10)
entry_Order_B = ttk.Entry(root)
entry_Order_B.grid(row=3, column=1, padx=10, pady=10)

tk.Label(root, text='Order type C').grid(row=4, column=0, padx=10, pady=10)
entry_Order_c = ttk.Entry(root)
entry_Order_c.grid(row=4, column=1, padx=10, pady=10)

ttk.Button(root, text='Predict', command=predict_total_orders).grid(row=5, column=0, padx=10, pady=10)

root.mainloop()

