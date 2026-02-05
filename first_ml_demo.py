import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. 讀取與準備資料
url = 'https://raw.githubusercontent.com/GrandmaCan/ML/main/Resgression/Salary_Data.csv'
data = pd.read_csv(url)
x = data[['YearsExperience']] # 使用雙括號確保它是 2D 格式
y = data['Salary']

# 2. 訓練模型 (計算出最適合的那條線)
model = LinearRegression()
model.fit(x, y)

# 3. 畫圖
plt.scatter(x, y, color='red', label='Actual Data') # 原始資料的散點
plt.plot(x, model.predict(x), color='blue', label='Regression Line') # 預測出的直線

# 4. 美化圖表
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.show()