# Customer Loss Prediction - Amazon Sales

**Predicting which orders will be Cancelled, before they are shipped.**

Dataset: Amazon Sales (128,975 orders) -> After cleaning: 125,848 orders
Target: `is_churn` (1 = Cancelled, 0 = Success)
Churn Rate: 14.56% (18,325 Cancelled out of 125,848 orders)

## 1. Business Problem
Every cancelled order means lost shipping cost, blocked stock, and wasted CS time.
Goal: Build an early warning system to flag high-risk orders, so CS can confirm them before they get cancelled.

## 2. Data Cleaning - Key Decisions

| Column | Decision | Reason |
| :--- | :--- | :--- |
| `fulfilled-by` | Drop column | 89,698 NULLs, duplicate of `Fulfilment` |
| `promotion-ids` | Drop column | 49,153 NULLs, NULL means no promo used |
| `ship-city/state` | Drop 33 rows | Only 0.02%, negligible |
| `Amount` | EXCLUDED FROM MODEL | **LEAKAGE.** 7,795 NULLs, 97% are Cancelled. NULL here is not missing data, it is a CONSEQUENCE of Cancel. |
| `Qty`, `Courier Status` | EXCLUDED FROM MODEL | **LEAKAGE.** Qty=0 for 12,701 Cancelled orders, Courier Status Cancelled is 98% Cancelled. These features are only known AFTER Cancel. |

**Target Definition:**
Churn = 1 if `Status == 'Cancelled'`. Success = `Shipped`, `Shipped - Delivered to Buyer`, `Shipped - Picked Up`.
Other statuses (Pending, Return, etc.) were excluded because they are not Churn vs Success.

## 3. EDA - Key Insights

1.  **Fulfilment:** Merchant (18.74%) is significantly riskier than Amazon (12.84%).
2.  **Interaction Effect:** The riskiest segment is Merchant + Standard (18.74%), while Amazon + Standard is actually the safest (4.47%). The risk is not about shipping speed, but about who processes the order.
3.  **Size:** XS has the highest churn (17.08%), with a clear ordering XS > S > M > L > XL. Size mismatch is a key Cancel trigger.
4.  **Category:** Set (14.95%) and kurta (14.86%) are highest. Dupatta (0%) was ignored because n < 5.
5.  **B2B:** B2B orders are much safer (8.50%) than B2C (14.60%).

## 4. Modeling - Without Leakage

**Features Used (Pre-Order Only):** `Fulfilment`, `ship-service-level`, `Category`, `Size`, `is_b2b`
**Forbidden Features:** `Amount`, `Qty`, `Courier Status` (Leakage)

**Class Imbalance:**
The dataset is imbalanced: Not Churn 85.44% vs Churn 14.56% (Ratio 5.86:1).
Therefore, Accuracy is not a valid metric. We used `class_weight='balanced'` and `scale_pos_weight=5.87`.
SMOTE was intentionally not used because the main features are categorical, so SMOTE synthesis would create unrealistic data, and the ratio is still manageable with class_weight.

**Split:** 80% Train (100,678) / 20% Test (25,170), Stratified, random_state=42

### Model Results

| Model | Accuracy | Precision Churn | Recall Churn | F1 Churn | AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (Predict All Safe) | 85.44% | 0% | 0% | 0% | 0.50 |
| **Logistic Regression** | 64.45% | 18.53% | 42.43% | 25.79% | **0.5705** |
| Random Forest | 61.19% | 17.95% | 46.63% | 25.92% | 0.5678 |
| XGBoost | 61.18% | 17.94% | 46.63% | 25.92% | 0.5674 |

**Confusion Matrix - Logistic Regression (Best Model):**
- Successfully caught 1,555 out of 3,665 Cancelled orders (Recall 42.43%)
- False alarms on 6,837 orders (False Positive)

**Why Did XGBoost Initially Fail?**
Without `scale_pos_weight`, XGBoost achieved 85.44% Accuracy but 0% Recall (it never predicted Churn). After adding `scale_pos_weight=5.87`, Recall increased to 46.63%. This proves Accuracy is misleading on imbalanced data.

### Feature Importance (XGBoost)
1. Fulfilment_Amazon (0.159)
2. Size_XS (0.087)
3. Category_Top (0.055)

## 5. Conclusion & Action Plan

1.  An honest model (without leakage) only achieves AUC 0.57. Order features alone are NOT ENOUGH for accurate Cancel prediction.
2.  A model with leakage (using Qty/Amount/Courier) can reach 95% Accuracy, BUT IT IS FAKE and unusable in production.
3.  For a production model, additional features are needed: waiting time, customer history, stock availability.
4.  **Action that can run right now (without a model):** Prioritize CS confirmation (WhatsApp within 1 hour) for **Merchant + Standard + Size XS** orders. This segment has the highest Cancel risk.

## 6. How to Run
```bash
pip install pandas scikit-learn xgboost matplotlib seaborn openpyxl
python 02_Modeling_Final.py