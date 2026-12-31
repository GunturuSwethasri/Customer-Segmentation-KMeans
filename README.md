# Customer Segmentation Using K-Means Clustering

## Project Overview
This project applies machine learning to segment mall customers based on their annual income and spending scores. K-Means clustering is used to identify customer groups with similar characteristics.

## Objectives
- Explore customer demographic and spending data.
- Identify customer segments using K-Means clustering.
- Visualize customer groups and their characteristics.
- Generate business insights and recommendations.

## Dataset
**Dataset:** Mall Customers Dataset  
**Records:** 200 customers  
**Features:**
- Customer ID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1–100)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## Methodology
1. Loaded and explored the dataset.
2. Checked for missing values and summarized the data.
3. Selected Annual Income and Spending Score as clustering features.
4. Used the Elbow Method to help select the number of clusters.
5. Applied K-Means clustering with 5 clusters.
6. Analyzed cluster characteristics.
7. Created visualizations and business recommendations.

## Results

| Cluster | Customers | Characteristics |
|---|---:|---|
| 0 | 81 | Moderate income and spending |
| 1 | 39 | High income and spending |
| 2 | 22 | Lower income, high spending |
| 3 | 35 | High income, low spending |
| 4 | 23 | Lower income and spending |

## Business Insights
- Premium loyalty benefits may help engage high-income, high-spending customers.
- Value-oriented offers may appeal to customers with lower income and high spending.
- Personalized promotions may encourage engagement among high-income, low-spending customers.
- Budget-friendly promotions may help engage lower-income, low-spending customers.

## Visualizations
The project includes:
- Customer demographic distributions
- Annual income and spending score distributions
- Elbow Method graph
- Customer segmentation scatter plot
- Correlation heatmap
- Cluster size comparison

## Dataset Limitation
The dataset does not contain individual purchase histories or product-category preferences. Spending Score is used as an indicator of spending behavior; actual purchase patterns cannot be determined from this dataset alone.

## Conclusion
K-Means clustering successfully grouped 200 customers into five segments based on annual income and spending scores. These segments can support data-driven customer engagement and marketing strategies.