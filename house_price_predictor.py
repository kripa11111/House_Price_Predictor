import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics


data = {
    'area': [1000, 1500, 2000, 2500, 3000],
    'bedrooms': [2, 3, 3, 4, 4],
    'price': [3000000, 4500000, 5000000, 6500000, 7000000]
}

df = pd.DataFrame(data)


X = df[['area', 'bedrooms']]
y = df['price']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


model = LinearRegression()
model.fit(X_train, y_train)


predictions = model.predict(X_test)


print("Mean Absolute Error:", metrics.mean_absolute_error(y_test, predictions))
print("R2 Score:", metrics.r2_score(y_test, predictions))


new_house = [[1800, 3]]
predicted_price = model.predict(new_house)

print("Predicted Price:", predicted_price[0])