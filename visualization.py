
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Set visualization style
sns.set_style("whitegrid")

# Create 2x2 subplot layout
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 1. Gender Distribution
sns.countplot(data=df, x="Gender", ax=axes[0, 0])
axes[0, 0].set_title("Customer Gender Distribution")

# 2. Age Distribution
sns.histplot(data=df, x="Age", bins=15, kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Customer Age Distribution")

# 3. Annual Income Distribution
sns.histplot(data=df, x="Annual Income (k$)", bins=15, kde=True, ax=axes[1, 0])
axes[1, 0].set_title("Annual Income Distribution")

# 4. Spending Score Distribution
sns.histplot(data=df, x="Spending Score (1-100)", bins=15, kde=True, ax=axes[1, 1])
axes[1, 1].set_title("Spending Score Distribution")

# Adjust layout
plt.tight_layout(pad=4.0, h_pad=4.0, w_pad=3.0)

# Save all graphs in one image
plt.savefig("customer_analysis.png")

# Display all graphs together
plt.show()

print("All four visualizations generated successfully!")
