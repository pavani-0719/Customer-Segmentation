# 🛍️ ShopInsight – Customer Segmentation Using K-Means

## 📌 Project Overview

ShopInsight is a Machine Learning project that groups retail store customers based on their annual income and spending scores using the **K-Means Clustering Algorithm**.

The project helps identify different customer segments, understand purchasing behaviour, and support data-driven business decisions.

## 🎯 Objectives

- Analyze customer purchasing patterns.
- Group customers into meaningful segments.
- Visualize customer distribution and behaviour.
- Predict the customer segment for new customer inputs.
- Build an interactive dashboard using Streamlit.

## 🧠 Machine Learning Algorithm

**K-Means Clustering**

- Algorithm: K-Means
- Number of clusters: 5
- Initialization: K-Means++
- Random state: 42
- Features used:
  - Annual Income (k$)
  - Spending Score (1-100)

## 👥 Identified Customer Segments

| Cluster | Customer Segment |
|---|---|
| 0 | Average Customers |
| 1 | Premium Customers |
| 2 | Enthusiastic Spenders |
| 3 | Careful Spenders |
| 4 | Low-Income, Low-Spending Customers |

## 📸 Project Screenshots

### Dashboard
![ShopInsight Dashboard](screenshots/dashboard1.png,dashboard2.png,dashboard3.png)

### Customer Segmentation
![Customer Clusters](screenshots/customer_segments.png)

### Elbow Method
![Elbow Method](screenshots/elbow_method.png)

## ✨ Key Features

- Customer data analysis
- Data visualization
- Elbow Method for selecting the number of clusters
- K-Means customer segmentation
- Cluster visualization with centroids
- New customer segment prediction
- Interactive Streamlit dashboard
- Customer data filtering and CSV download

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 📂 Project Structure

```text
Customer_Segmentation/
│
├── Mall_Customers.csv
├── data_analysis.py
├── visualization.py
├── elbow_method.py
├── model_training.py
├── app.py
├── kmeans_model.pkl
├── clustered_customers.csv
├── customer_analysis.png
├── elbow_graph.png
├── customer_clusters.png
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Customer_Segmentation
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

## 📊 Dataset

Dataset: Mall Customer Segmentation Dataset

Source: [Kaggle – Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

The dataset contains customer information such as age, gender, annual income, and spending score.

## 🚀 Future Enhancements

- Add more customer features.
- Compare different clustering algorithms.
- Improve customer behaviour analysis.
- Deploy the dashboard online.

## 👩‍💻 Developed By

**Pavani Kedareswari Devi**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: https://github.com/pavani-0719

---

⭐ If you find this project interesting, consider giving it a star!