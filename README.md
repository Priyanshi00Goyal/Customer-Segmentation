# Customer Segmentation Using K-Means Clustering

An interactive Machine Learning application that groups customers into meaningful segments based on their annual income and spending behavior. Built with Python, Scikit-learn, and Streamlit.

<p align="center">
  <a href="https://customer-segmentation-priyanshi.streamlit.app/"><strong>🚀 Live Demo</strong></a>
  &nbsp; | &nbsp;
  <a href="https://github.com/Priy anshi00Goyal/Customer-Segmentation"><strong>💻 GitHub Repository</strong></a>
</p>

## Overview

Customer segmentation helps businesses understand different customer groups and make more informed marketing and business decisions.

This project applies **K-Means clustering**, an unsupervised Machine Learning algorithm, to the Mall Customers dataset. Customers are grouped using two features:

- **Annual Income (k$)** — annual income measured in thousands of dollars.
- **Spending Score (1–100)** — a score representing customers' spending behavior.

The project includes a trained clustering model, an interactive Streamlit dashboard, visualizations, and a Jupyter notebook for data exploration and model development.

## Key Features

- **Interactive Dashboard:** Explore customer data and clustering results through a clean, light-themed Streamlit interface.
- **Customer Segmentation:** Group customers into five clusters using K-Means.
- **Data Visualization:** Understand customer distributions and segment patterns using visual analytics.
- **Customer Exploration:** Explore customer records and their income and spending characteristics.
- **Segment Prediction:** Assign a customer to a cluster based on the selected input features.
- **Model Evaluation:** Evaluate clustering quality using the silhouette score.
- **Reusable Model Artifacts:** Load the trained K-Means model, scaler, and feature configuration.
- **Jupyter Notebook:** Explore the analysis and model-building workflow.

## Model Results

| Metric | Result |
|---|---|
| Dataset records | 200 customers |
| Features used | 2 |
| Clustering algorithm | K-Means |
| Number of clusters | 5 |
| Silhouette score | **0.5547** |

### Cluster Distribution

| Cluster ID | Number of Customers |
|---|---:|
| Cluster 0 | 81 |
| Cluster 1 | 39 |
| Cluster 2 | 22 |
| Cluster 3 | 35 |
| Cluster 4 | 23 |
| **Total** | **200** |

The silhouette score of **0.5547** indicates a reasonable degree of separation between clusters for this dataset. The score ranges from -1 to 1, with higher values generally indicating better-defined clusters.

*Note: Cluster IDs are arbitrary labels assigned by the algorithm; they do not represent a ranking.*

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Model Persistence:** Joblib
- **Development and Analysis:** Jupyter Notebook

## Project Structure

```text
Customer-Segmentation/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── raw/
│       └── Mall_Customers.csv
│
├── models/
│   ├── features.pkl
│   ├── kmeans_model.pkl
│   └── scaler.pkl
│
└── notebooks/
    └── customer_segmentation.ipynb
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Priy anshi00Goyal/Customer-Segmentation.git
cd Customer-Segmentation
```

### 2. Create a virtual environment

```bash
py -m venv .venv
```

Activate it in Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Streamlit will provide a local URL, usually `http://localhost:8501`, where you can interact with the application.

## How It Works

1. **Data Loading:** Load the Mall Customers dataset and select annual income and spending score.
2. **Data Preprocessing:** Scale the selected features to support distance-based clustering.
3. **Model Training:** Apply K-Means clustering with five clusters.
4. **Model Evaluation:** Calculate the silhouette score to assess clustering quality.
5. **Model Persistence:** Save the trained model, scaler, and feature configuration using Joblib.
6. **Interactive Visualization:** Display cluster insights and allow users to explore customer segments through Streamlit.

The application uses the saved model artifacts so the trained clustering model can be reused without retraining every time the app starts.

## Dataset

The project uses the **Mall Customers dataset**, which contains 200 customer records and includes demographic and spending-related information.

The model uses only annual income and spending score for clustering.

The dataset is included in `data/raw/Mall_Customers.csv`.

## Future Improvements

- Compare different values of K using the elbow method and silhouette analysis.
- Add more customer attributes to explore alternative segmentation strategies.
- Improve segment interpretation with business-oriented recommendations.
- Evaluate clustering stability across different preprocessing and modeling choices.

## What I Learned

Through this project, I strengthened my understanding of:

- Unsupervised Machine Learning
- K-Means clustering
- Feature scaling and distance-based algorithms
- Cluster evaluation using the silhouette score
- Data visualization and exploratory data analysis
- Saving and loading trained models with Joblib
- Building and deploying interactive ML applications with Streamlit

## Author

**Priyanshi Goyal**

B.Tech Computer Science and Engineering | Aspiring Machine Learning Engineer

- **GitHub:** https://github.com/Priyanshi00Goyal
- **LinkedIn:** https://www.linkedin.com/in/priyanshi-goyal-a72b42379/
- **LeetCode:** https://leetcode.com/u/Priyanshi00/

---

If you find this project useful, consider giving the repository a ⭐ on GitHub!

*Built as part of my hands-on journey in Machine Learning and Python development.*
