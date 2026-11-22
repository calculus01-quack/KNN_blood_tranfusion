import pandas as pd
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score)
test_data=pd.read_csv("test_csv.csv")
predict_data=pd.read_csv("predict_csv.csv")
if len(test_data) != len(predict_data):
    raise ValueError("Hai file khong co cung so hang!")
if not test_data.iloc[:, :-1].equals(predict_data.iloc[:, :-1]):
    raise ValueError("Du lieu X trong hai file khong khop!")
dung_sai=test_data["y_test"]==predict_data["y_predict"]
tong=len(dung_sai)
dung=int(dung_sai.sum())
sai=tong-dung
print("Tong so mau:", tong)
print("Du doan dung:", dung)
print("Du doan sai:", sai)
print(f"Accuracy: {(dung/tong)*100:.2f}%")
result = test_data.copy()
result["y_predict"] = predict_data["y_predict"]
result["Dung_sai"] = dung_sai
result.to_csv("final_result.csv", index=False)
y_true=result["y_test"]
y_pred=result["y_predict"]
tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
accuracy = accuracy_score(y_true, y_pred)
for label in [0, 1]:
    precision = precision_score(y_true, y_pred, pos_label=label)
    recall = recall_score(y_true, y_pred, pos_label=label)
    f1 = f1_score(y_true, y_pred, pos_label=label)
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")
so_lop_0 = int((y_true == 0).sum())
so_lop_1 = int((y_true == 1).sum())
ty_le_bo_sot = fn / (tp + fn)
