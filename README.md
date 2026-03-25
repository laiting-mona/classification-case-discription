# Camera Damage Classification

This repository implements binary classification to predict camera damage (`broken`) at store locations using sales and location data. The analysis compares Logistic Regression and Random Forest, including exploratory analysis, model evaluation, and cost-sensitive threshold optimization.

## Project Overview

The project processes store sales data (`sales-data-fixed.csv`) and damage labels (`broken-labels-6.csv`) to predict camera damage risk. Key steps include outlier removal, feature engineering (club activity rate), balance checks, model training, and performance comparison via confusion matrices and ROC curves.

## Key Components

- **Data Preprocessing**: Outlier removal (IQR method), club activity aggregation by location, positive sales filter.
- **Exploratory Analysis**: Numeric summaries (temperature, distance, etc.), categorical proportions (building type, indoor/outdoor).
- **Modeling**: Logistic regression (GLM) and Random Forest (10,000 trees).
- **Evaluation**: Confusion matrices, AUC-ROC curves, feature importance (Gini).
- **Business Context**: Cost-based threshold (camera $2000 vs damage $10000). 

## Requirements

- R 4.0+
- Core: `dplyr`, `readr`, `tidyr`, `ggplot2`
- Modeling: `caret`, `randomForest`, `ranger`
- Evaluation: `pROC`

Install via:
```r
install.packages(c("dplyr", "ggplot2", "caret", "randomForest", "pROC"))
```

## Usage

1. Place `sales-data-fixed.csv` and `broken-labels-6.csv` in repository root.
2. Run: `rmarkdown::render("Classification-demo.Rmd")`.
3. Outputs include summary tables, density plots, coefficient tables, confusion matrices, ROC curves.

## Results Structure

| Analysis | Output Description |
|----------|-------------------|
| Summary Statistics | Numeric means and categorical proportions by `broken` status |
| EDA Visuals | Density plots (distance, club activity), bar charts (building type, indoor) |
| Logistic Regression | Coefficient table with p-values |
| Random Forest | Variable importance (MeanDecreaseGini) |
| Model Comparison | Confusion matrices, ROC curve with AUC scores |

Seed: 666; 80/20 train-test split. 

## Code Highlights

**Preprocessing and outlier removal**:
```r
remove_outliers <- function(x) {
  q1 <- quantile(x, 0.25, na.rm = TRUE)
  q3 <- quantile(x, 0.75, na.rm = TRUE)
  x >= (q1 - 1.5 * (q3 - q1)) & x <= (q3 + 1.5 * (q3 - q1))
}
```

**Model training**:
```r
# Logistic Regression
logit_model <- glm(broken ~ weekend + club_activity_rate + building_type + 
                   indoor + distance_to_store, family = "binomial", data = train_data)

# Random Forest
rf_model <- randomForest(formula, data = train_data, ntree = 10000, importance = TRUE)
```

**Threshold optimization**:
```r
camera_cost <- 2000; damage_cost <- 10000
threshold <- camera_cost / damage_cost  # 0.2
```

**ROC comparison**:
```r
roc_df_all <- rbind(roc_df_logit, roc_df_rf)
ggplot(roc_df_all, aes(x = fpr, y = tpr, color = model)) + geom_line()
```



## Key Features

- IQR outlier detection across temperature, distance, sales.
- Location-level aggregation (club activity rate).
- Dual-model approach with direct performance comparison.
- Business-driven decision threshold (cost-benefit ratio).
- Comprehensive EDA with both numeric and categorical balance checks.

## Limitations

- Requires proprietary CSV data (not included).
- Assumes location-level uniqueness after aggregation.
- Fixed 0.5 classification threshold alongside cost-based threshold.
- No cross-validation or hyperparameter tuning.

## Author

Ting-Ying Lai  
National Taiwan University  
Machine Learning Portfolio
