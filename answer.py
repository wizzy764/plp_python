# -----------------------------
# Import Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Task 1: Load and Explore Data
# -----------------------------
try:
    from sklearn.datasets import load_iris
    iris = load_iris()
    
    # Convert to DataFrame
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['species'].map(species_map)
    
    print("Dataset loaded successfully.\n")
except Exception as e:
    print("Error loading dataset:", e)

# Display first few rows
print("First five rows:")
print(df.head(), "\n")

# Check structure and missing values
print("Dataset info:")
print(df.info(), "\n")

print("Missing values per column:")
print(df.isnull().sum(), "\n")

# Clean data (drop missing values if any)
df = df.dropna()
print("Data cleaned. Remaining missing values:")
print(df.isnull().sum(), "\n")

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------

# Summary statistics
print("Basic Statistics:")
print(df.describe(), "\n")

# Group by species and compute mean of numeric columns
group_means = df.groupby("species").mean()
print("Mean Measurements Per Species:")
print(group_means, "\n")

# Observations / Findings
print("Observations:")
print("- Setosa generally has the smallest measurements.")
print("- Virginica tends to have the largest petal length and width.")
print("- Versicolor measurements lie between Setosa and Virginica.\n")

# -----------------------------
# Task 3: Data Visualization
# -----------------------------

# 1️⃣ Line Chart — Sepal Length Trend
plt.figure(figsize=(8,4))
plt.plot(df['sepal length (cm)'])
plt.title("Line Chart: Sepal Length Trend Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.grid(True)
plt.show()

# 2️⃣ Bar Chart — Average Petal Length per Species
plt.figure(figsize=(8,4))
df.groupby("species")['petal length (cm)'].mean().plot(kind='bar', color=['skyblue','orange','green'])
plt.title("Bar Chart: Average Petal Length Per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️⃣ Histogram — Sepal Length Distribution
plt.figure(figsize=(8,4))
plt.hist(df['sepal length (cm)'], bins=15, edgecolor='black', color='lightgreen')
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter Plot — Sepal Length vs Petal Length
plt.figure(figsize=(6,4))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='Set1')
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# -----------------------------
# Final Observations
# -----------------------------
print("Final Observations:")
print("- Setosa has the smallest petals and sepals, well-separated from other species.")
print("- Virginica has the largest petal dimensions, showing high variability.")
print("- Positive correlation between sepal length and petal length is visible in scatter plot.")
print("- Histogram indicates sepal length is slightly right-skewed.")
