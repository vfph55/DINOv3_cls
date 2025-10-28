import numpy as np
import pandas as pd

csv_file = ['/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_1.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_2.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_3.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_4.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_5.csv']


dfs = []
for file in csv_file:
    df = pd.read_csv(file)
    dfs.append(df)
df = pd.concat(dfs,ignore_index=True)

print(df.shape)
iflower = ((df['w']>=80) & (df['h']>=80)).sum()
print(iflower) 