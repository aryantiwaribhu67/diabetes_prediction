import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
ds=pd.read_csv("diabetes.csv")
x=ds.drop("Outcome",axis=1)
y=ds["Outcome"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)
y_predict=model.predict(x_test)
accuracy=accuracy_score(y_test,y_predict)
joblib.dump(model,"model.pkl")
print("model saved succesfully")

