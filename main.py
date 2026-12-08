
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical



df = pd.read_csv("winequality-red.csv", delimiter=';')
print(df.head())

X = df.drop(columns=["quality"])
y = df["quality"]

y = to_categorical(y - y.min())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
     

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)