# Week 1: Explore a Dataset – Titanic Analysis

A beginner-friendly Exploratory Data Analysis (EDA) project using Python, pandas, Matplotlib, and Seaborn.

## Project Objective

Explore the Titanic passenger dataset to understand its structure, data types, missing values, summary statistics, and relationships between numerical features. Create visualizations to communicate important patterns.

## Tools and Technologies

- Python
- pandas
- Matplotlib
- Seaborn
- Jupyter Notebook / Google Colab

## Dataset

**Titanic: Machine Learning from Disaster**  
[Kaggle dataset page](https://www.kaggle.com/competitions/titanic/data)

Download `train.csv` from Kaggle and place it in the project root directory. The dataset file is not included in this repository.

## Project Structure

```text
week1-titanic-dataset/
│
├── analyze.py
├── Week_1_Explore_a_Dataset.ipynb
├── requirements.txt
├── .gitignore
├── README.md
└── outputs/
    ├── survival_distribution.png
    ├── passengers_by_sex.png
    ├── missing_values.png
    └── correlation_heatmap.png
```

## How to Run

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Download `train.csv` from Kaggle and put it beside `analyze.py`.
4. Run:

   ```bash
   python analyze.py
   ```

5. The script prints dataset information and saves four charts in the `outputs/` folder.

You can also upload the notebook to Google Colab and run its cells there.

## Analysis Tasks

### 1. Dataset overview
- Number of rows and columns
- Data types of each column
- Missing values
- Descriptive statistics

### 2. Visualizations
1. **Survival distribution:** compares the number of passengers who survived and did not survive.
2. **Passenger distribution by sex:** displays the number of male and female passengers.
3. **Missing values:** identifies columns with incomplete information.
4. **Correlation heatmap:** visualizes linear relationships among numerical variables.

## Key Observations

For the standard Kaggle training dataset (891 rows):

- 342 passengers survived and 549 did not survive.
- The dataset contains more male passengers (577) than female passengers (314).
- `Cabin` has 687 missing entries, `Age` has 177, and `Embarked` has 2.
- Correlation indicates association between numerical variables; it does not prove causation.

The script calculates the results and charts from the actual CSV supplied by the user.

## Machine Learning Concepts

- **Supervised learning:** learns from labelled examples. Examples include spam detection and house-price prediction.
- **Unsupervised learning:** discovers patterns in unlabelled data. Examples include customer segmentation and grouping products by purchasing patterns.

## References

- [IBM – Supervised vs. Unsupervised Learning](https://www.ibm.com/think/topics/supervised-vs-unsupervised-learning)
- [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)
- [Google Colab](https://colab.research.google.com/)

## Author

Created as part of a Week 1 practical assignment on dataset exploration.
