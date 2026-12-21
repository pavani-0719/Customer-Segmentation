
import pandas as pd

# Load the dataset
df = pd.read_csv("Mall_Customers.csv")

# Display first 5 rows
print("FIRST 5 CUSTOMERS:")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Check for missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Display statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())
