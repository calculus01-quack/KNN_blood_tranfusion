import pandas as pd
df=pd.read_csv("blood_tranfusion_raw.csv")
print("Kich thuoc dataset:", df.shape)
print("So du lieu thieu:", df.isnull().sum())
print("Phan tram du lieu thieu:", (df.isnull().mean()*100).round(2))