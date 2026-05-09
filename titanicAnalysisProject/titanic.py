import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

# Importing the dataset
dataset = pd.read_csv("titanic.csv")

# Creating matrices for features and target
X = dataset.iloc[:,[2,4,5,6,7,9,11]].values
y = dataset.iloc[:,1].values

# Splitting into training and testing dataset
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Handling Missing values column wise - age, embarked (deleted the column cabin)
ageImputer = SimpleImputer(missing_values=np.nan,strategy="median")
X_train[:,[2]] = ageImputer.fit_transform(X_train[:,[2]])
X_test[:,[2]] = ageImputer.transform(X_test[:,[2]])
embarkedImputer = SimpleImputer(missing_values = np.nan,strategy = "most_frequent")
X_train[:,[6]] = embarkedImputer.fit_transform(X_train[:,[6]])
X_test[:,[6]] = embarkedImputer.transform(X_test[:,[6]])

# Encoding categorical values
# Sex Encoding
# Embarked Encoding
columnTransformer = ColumnTransformer(transformers = [('encoding',OneHotEncoder(drop="first"),[1,6])],remainder="passthrough")
X_train = np.array(columnTransformer.fit_transform(X_train))
X_test = np.array(columnTransformer.transform(X_test))


# Feature scaling (Age,Sibsp,Parch,Fare)
scaler = StandardScaler()
X_train[:,4:] = scaler.fit_transform(X_train[:,4:])
X_test[:,4:] = scaler.transform(X_test[:,4:])


