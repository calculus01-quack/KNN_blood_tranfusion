import pandas as pd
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