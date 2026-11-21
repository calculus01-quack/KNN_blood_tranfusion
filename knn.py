from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
df=pd.read_csv("blood_tranfusion_raw.csv")
x=df.iloc[:,:-1]
y=df.iloc[:, -1]
x_train, x_test, y_train, y_test=train_test_split(x, y, test_size=0.2, random_state=67, stratify=y)
scalar=StandardScaler()
x_train_scaled=scalar.fit_transform(x_train)
x_test_scaled=scalar.transform(x_test)
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train_scaled, y_train)
y_pred=knn.predict(x_test_scaled)
test_csv=x_test.copy()
test_csv["y_test"]=y_test
test_csv.to_csv("test_csv.csv", index=False)
predict_csv=x_test.copy()
predict_csv["y_predict"]=y_pred
predict_csv.to_csv("predict_csv.csv", index=False)