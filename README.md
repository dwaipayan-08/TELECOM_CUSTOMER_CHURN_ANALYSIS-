# Telecom Customer Churn Analysis Using Machine Learning

A mini-project that explores telecom customer behaviour, segments
customers using clustering algorithms, and predicts customer churn using
supervised machine learning.

## Project Overview

Customer churn occurs when a customer stops using a company's services.
This project analyses the IBM Telco Customer Churn dataset to identify
patterns associated with churn, group similar customers, and build
models that predict whether a customer is likely to leave.

The project was developed in **Python using Google Colab**.

## Dataset

-   **Dataset:** IBM Telco Customer Churn
-   **Records:** 7,043
-   **Attributes:** 21
-   **Target column:** `Churn`
-   **Target encoding:** `No = 0`, `Yes = 1`

Dataset source: [IBM Telco Customer Churn
CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

The dataset includes customer tenure, contract type, subscribed
services, monthly charges, total charges, payment method, and churn
status.

## Project Objectives

-   Explore telecom customer data and churn distribution.
-   Clean and preprocess the dataset.
-   Segment customers using clustering algorithms.
-   Predict customer churn using classification algorithms.
-   Evaluate model performance using multiple metrics.
-   Compare classification performance with and without K-Means cluster
    labels.
-   Identify customer segments that may need retention attention.

## Methods and Algorithms

### Data preprocessing

-   Checked missing values and duplicate records.
-   Converted `TotalCharges` to numeric and handled missing values using
    the median.
-   Examined numerical outliers using the IQR method.
-   Encoded categorical features using One-Hot Encoding.
-   Used an 80:20 stratified train-test split.
-   Scaled numerical features for clustering.
-   Applied SMOTE to address class imbalance in the training data.

### Customer segmentation --- unsupervised learning

  Algorithm                 Purpose
  ------------------------- -----------------------------------------------------
  K-Means                   Groups customers into a selected number of clusters
  Hierarchical Clustering   Builds nested groups of similar customers
  DBSCAN                    Finds dense groups and identifies noise points

### Churn prediction --- supervised learning

  Algorithm             Purpose
  --------------------- ---------------------------------------------------
  Decision Tree         Predicts churn using feature-based decision rules
  Naive Bayes           Predicts churn using class probabilities
  Logistic Regression   Estimates the probability of churn

## Results

### Classification results on the test set

  Algorithm               Accuracy   Precision   Recall   F1-score   ROC-AUC
  --------------------- ---------- ----------- -------- ---------- ---------
  Decision Tree             0.7722      0.5654   0.6123     0.5879    0.8201
  Naive Bayes               0.6998      0.4630   0.8209     0.5921    0.8030
  Logistic Regression       0.7374      0.5034   0.7941     0.6162    0.8400

In these test results, Logistic Regression achieved the highest F1-score
and ROC-AUC. Naive Bayes achieved the highest recall, while Decision
Tree achieved the highest accuracy.

### Stratified 5-fold cross-validation

  Algorithm               Accuracy   Precision   Recall   F1-score   ROC-AUC
  --------------------- ---------- ----------- -------- ---------- ---------
  Decision Tree             0.7746      0.5721   0.6140     0.5907    0.8006
  Naive Bayes               0.7073      0.4711   0.8341     0.6019    0.8193
  Logistic Regression       0.7563      0.5274   0.7873     0.6314    0.8449

Logistic Regression recorded the highest average F1-score and ROC-AUC in
the supplied cross-validation results.

### Customer segment summary

  -----------------------------------------------------------------------
      Cluster   Customers     Churned     Average     Average  Churn rate
                            customers      tenure     monthly 
                                         (months)     charges 
  ----------- ----------- ----------- ----------- ----------- -----------
            0       1,214          88       30.22       21.11       7.25%

            1       1,885         285       57.36       88.59      15.12%

            2       2,535       1,122       15.07       68.32      44.26%
  -----------------------------------------------------------------------

Cluster 2 had the highest observed churn rate (44.26%) and the lowest
average tenure (15.07 months) among the three segments. It may be a
priority segment for customer-retention analysis.

### Most important Decision Tree features

The highest feature-importance values in the supplied output were:

1.  `Contract_Month-to-month` --- 0.496588
2.  `OnlineSecurity_No` --- 0.146158
3.  `PaymentMethod_Electronic check` --- 0.102654
4.  `MonthlyCharges` --- 0.050096
5.  `TechSupport_No` --- 0.035134

Feature importance indicates how much a feature contributed to this
fitted Decision Tree; it does not establish a cause-and-effect
relationship.

### Comparison with and without cluster labels

Adding K-Means cluster labels did not consistently improve model
performance in the supplied comparison. For example, the Logistic
Regression F1-score changed from 0.6162 without cluster labels to 0.6146
with cluster labels.

## Repository Contents

Expected project folder structure:

``` text
Telecom-Customer-Churn-Analysis/
├── README.md
├── Telecom_Customer_Churn_Analysis.ipynb
└── Telecom_Customer_Churn_Analysis_Report.docx
```

If you add screenshots or exported charts, you can place them in a
separate `outputs/` folder and update this README with their filenames.

## How to Run

### Option 1: Google Colab

1.  Download or clone this repository.
2.  Open `Telecom_Customer_Churn_Analysis.ipynb` in Google Colab.
3.  Run the notebook cells in order.
4.  If the notebook asks for a dataset file, download the CSV from the
    dataset link above and upload it to the Colab session, or update the
    notebook's data-loading cell to use the raw CSV URL.

### Option 2: Run locally

1.  Install Python 3.

2.  Clone the repository:

    ``` bash
    git clone https://github.com/YOUR-USERNAME/Telecom-Customer-Churn-Analysis.git
    cd Telecom-Customer-Churn-Analysis
    ```

3.  Install the libraries used by the notebook:

    ``` bash
    pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy
    ```

4.  Open the notebook using Jupyter:

    ``` bash
    jupyter notebook
    ```

    Then open `Telecom_Customer_Churn_Analysis.ipynb` and run the cells
    in order.

> Replace `YOUR-USERNAME` in the clone URL with your GitHub username.
> Depending on the exact notebook imports, you may need to install
> additional packages.

## Business Takeaways

-   Cluster 2 is the highest-churn segment in the supplied cluster
    summary.
-   Customers with shorter tenure in this segment may warrant early
    engagement.
-   The Decision Tree identifies month-to-month contracts as its most
    influential feature in this fitted model.
-   Telecom companies could review customer feedback, service quality,
    contract options, and pricing for high-risk groups.

These are analytical observations and suggested areas for investigation,
not guarantees that a particular intervention will prevent churn.

## Limitations

-   The reported scores are specific to this dataset, preprocessing
    workflow, and model settings.
-   Cluster labels depend on the selected features and clustering
    parameters.
-   Model metrics should be interpreted together; accuracy alone may be
    misleading when classes are imbalanced.
-   Feature importance and cluster associations do not prove causation.
-   For a more rigorous production workflow, fit preprocessing and
    resampling steps only on training folds using a pipeline.

## Future Improvements

-   Tune model hyperparameters and clustering settings.
-   Evaluate additional models and calibration methods.
-   Use a preprocessing and resampling pipeline within cross-validation.
-   Add explainability tools and more detailed customer-level insights.
-   Test retention strategies using real business outcomes.

## Tools and Technologies

-   Python
-   Google Colab / Jupyter Notebook
-   Pandas and NumPy
-   Matplotlib and Seaborn
-   Scikit-learn
-   Imbalanced-learn (SMOTE)

## Author

**Your Name**\
Add your name, course, institution, or contact details here if you want
them displayed publicly.

------------------------------------------------------------------------

This project was created for academic and learning purposes.
