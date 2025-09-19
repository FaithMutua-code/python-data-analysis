# iris_data_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset

try:
    # Load Iris dataset from sklearn
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("First 5 rows of the dataset:")
    print(df.head())

    print("\nDataset info:")
    print(df.info())

    print("\nChecking for missing values:")
    print(df.isnull().sum())

    # No missing data in iris, but in case there were:
    # df = df.dropna()  # or df.fillna(method='ffill', inplace=True)

except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Task 2: Basic Data Analysis

print("\nBasic statistics of numerical columns:")
print(df.describe())

print("\nMean of numerical columns grouped by species:")
grouped_means = df.groupby('species').mean()
print(grouped_means)

# Observations:
# - You can add observations here or print statements as needed
print("\nObservation: Setosa species tends to have smaller sepal and petal sizes compared to others.")

# Task 3: Data Visualization

sns.set(style="whitegrid")  # nicer style

# 1. Line chart showing trends over samples (not really time-series but shows trends)
plt.figure(figsize=(8, 5))
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.plot(subset.index, subset['sepal length (cm)'], label=species)
plt.title('Sepal Length Trend by Sample Index')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# 2. Bar chart: average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x=grouped_means.index, y=grouped_means['petal length (cm)'])
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.tight_layout()
plt.show()

# 3. Histogram of sepal width distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['sepal width (cm)'], bins=20, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4. Scatter plot: sepal length vs petal length colored by species
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='bright')
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()
