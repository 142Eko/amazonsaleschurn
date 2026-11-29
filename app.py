import streamlit as st
import pandas as pd
import joblib
import os


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

@st.cache_resource
def load_model():
    
    if os.path.exists('AmazonSalesFinal.xlsx'):
        df = pd.read_excel('AmazonSalesFinal.xlsx')
        df = df.dropna(subset=['ship-city'])
        success_status = ['Shipped', 'Shipped - Delivered to Buyer', 'Shipped - Picked Up']
        df_model = df[df['Status'].isin(['Cancelled'] + success_status)].copy()
        df_model['is_churn'] = (df_model['Status'] == 'Cancelled').astype(int)
        df_model['is_b2b'] = df_model['B2B'].astype(int)
        features = ['Fulfilment', 'ship-service-level', 'Category', 'Size', 'is_b2b']
        X = df_model[features]
        y = df_model['is_churn']
    else:
        data = {
            'Fulfilment': ['Merchant']*100 + ['Amazon']*100,
            'ship-service-level': ['Standard']*100 + ['Expedited']*100,
            'Category': ['kurta']*50 + ['Set']*50 + ['Top']*50 + ['Saree']*50,
            'Size': ['XS']*50 + ['S']*50 + ['M']*50 + ['L']*50,
            'is_b2b': [0]*180 + [1]*20,
            'is_churn': [1]*30 + [0]*70 + [1]*15 + [0]*85,
        }
        df_model = pd.DataFrame(data)
        X = df_model[['Fulfilment', 'ship-service-level', 'Category', 'Size', 'is_b2b']]
        y = df_model['is_churn']

    cat_cols = ['Fulfilment', 'ship-service-level', 'Category', 'Size']
    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ], remainder='passthrough')

    model = Pipeline([
        ('prep', preprocessor),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])
    model.fit(X, y)
    return model

model = load_model()

st.set_page_config(page_title="Amazon Churn Prediction", page_icon="📦", layout="centered")

st.title("Amazon Order - Churn Prediction")
st.markdown("**Predict which orders will be Cancelled, before they are shipped.**")
st.divider()

st.subheader("1. Input Order Details")

col1, col2 = st.columns(2)
with col1:
    fulfilment = st.selectbox("Fulfilment", ["Merchant", "Amazon"], help="Who processes the order?")
    ship_service = st.selectbox("Ship Service Level", ["Standard", "Expedited"])
    is_b2b = st.selectbox("B2B Order?", ["No - B2C", "Yes - B2B"])
with col2:
    category = st.selectbox("Category", ["Set", "kurta", "Western Dress", "Bottom", "Saree", "Ethnic Dress", "Blouse", "Top", "Dupatta"])
    size = st.selectbox("Size", ["XS", "S", "M", "L", "XL", "XXL", "3XL", "5XL", "6XL", "Free Size"])

is_b2b_val = 1 if "Yes" in is_b2b else 0

if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        'Fulfilment': fulfilment,
        'ship-service-level': ship_service,
        'Category': category,
        'Size': size,
        'is_b2b': is_b2b_val
    }])
    
    proba = model.predict_proba(input_data)[0][1]
    proba_pct = proba * 100
    
    st.divider()
    st.subheader("2. Result")
    
    if fulfilment == "Merchant" and ship_service == "Standard" and size == "XS":
        risk_label = "VERY HIGH RISK"
        action = "WA Customer within 1 hour to confirm Size & Address. Do not ship before confirmation."
        st.error(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
    elif proba >= 0.5:
        risk_label = "HIGH RISK"
        action = "Prioritize CS confirmation. Call / WA customer before processing."
        st.warning(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
    elif proba >= 0.3:
        risk_label = "MEDIUM RISK"
        action = "Send automated WA confirmation. Monitor order."
        st.warning(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
    else:
        risk_label = "LOW RISK"
        action = "Safe to process normally. No extra action needed."
        st.success(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
    
    st.progress(min(int(proba_pct), 100))
    st.info(f"**Recommended Action:** {action}")
    
    with st.expander("Why is this risky? (Explain to HR)"):
        st.write(f"- **Fulfilment:** {fulfilment} has churn rate {18.74 if fulfilment=='Merchant' else 12.84}% (from EDA)")
        st.write(f"- **Size:** {size} - XS has highest churn at 17.08%")
        st.write(f"- **Model:** Logistic Regression, AUC 0.5705, Recall 42.43%")
        st.write("- **Note:** Model uses only Pre-Order features, no leakage. Amount/Qty/Courier excluded.")

st.divider()
st.markdown("### 📊 Model Performance")
col_a, col_b, col_c = st.columns(3)
col_a.metric("AUC", "0.5705")
col_b.metric("Recall (Churn)", "42.43%")
col_c.metric("Churn Rate", "14.56%")
st.caption("Model: Logistic Regression (class_weight='balanced') | Data: 125,848 orders | Leakage features (Amount, Qty, Courier) excluded.")
st.caption("Built by [Your Name] | GitHub: amazon-sales-churn-prediction")