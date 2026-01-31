import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#load the dataset
df = pd.read_csv("housing_data.csv")
df.isnull().sum().sort_values(ascending=False)


# clean numeric columns safely
df['GrLivArea'] = (
    df['GrLivArea']
    .astype(str)
    .str.extract(r'(\d+\.?\d*)')[0]
)

df['SalePrice'] = (
    df['SalePrice']
    .astype(str)
    .str.extract(r'(\d+\.?\d*)')[0]
)

df['GrLivArea'] = pd.to_numeric(df['GrLivArea'], errors='coerce')
df['SalePrice'] = pd.to_numeric(df['SalePrice'], errors='coerce')

df.dropna(subset=['GrLivArea', 'SalePrice'], inplace=True)

sns.scatterplot(x='GrLivArea', y='SalePrice', data=df)
plt.show()


# View first few rows
df.head()
df.shape  # Rows & columns
df.info()       # Data types & missing values
df.describe()   # Statistical summary


df.isnull().sum()
df.fillna({'SalePrice': df['SalePrice'].median()}, inplace=True)
df.duplicated().sum()
df.drop_duplicates(inplace=True)
sns.boxplot(x=df['SalePrice'])
plt.title("Outlier Detection - SalePrice")
plt.show()

#UNIVARIATE ANALYSIS

plt.figure(figsize=(8,5))
sns.histplot(df['SalePrice'], kde=True)
plt.title("Distribution of House Prices")
plt.show()

features = ['BedroomAbvGr', 'FullBath', 'GrLivArea']

for col in features:
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

#MULTIVARIATE ANALYSIS

import matplotlib.pyplot as plt
import seaborn as sns

# Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Scatter plot: Area vs Price
sns.scatterplot(x='GrLivArea', y='SalePrice', data=df)
plt.title("Price vs Square Footage")
plt.xlabel("Ground Living Area (Sqft)")
plt.ylabel("Sale Price")
plt.show()

df['Price_per_sqft'] = df['SalePrice'] / df['GrLivArea']

df['Property_Age'] = 2025 - df['YearBuilt']

sns.scatterplot(x='Property_Age', y='SalePrice', data=df)
plt.title("Price vs Property Age")
plt.show()

sns.boxplot(x='BedroomAbvGr', y='SalePrice', data=df)
plt.title("Bedrooms vs Price")
plt.show()

df['Date'] = pd.to_datetime(df['YrSold'])
df['Year'] = df['Date'].dt.year

price_trend = df.groupby('YearBuilt')['SalePrice'].mean()

plt.figure(figsize=(8,5))
price_trend.plot()
plt.title("Average House Price Trend Over Time")
plt.xlabel("Year")
plt.ylabel("Average Price")
plt.show()

sns.boxplot(x='GarageArea', y='SalePrice', data=df)
plt.title("Garage Impact on Price")
plt.show()

sns.boxplot(x='PoolArea', y='SalePrice', data=df)
plt.title("Swimming Pool Impact on Price")
plt.show()





