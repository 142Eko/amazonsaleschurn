import streamlit as st
import pandas as pd
import joblib
import os
import io

# --- CSS---
st.markdown("""
<style>
    .block-container {
        padding-top: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 100%;
    }

    [data-testid="stDataFrame"] {
        width: 100%;
        overflow-x: auto;
    }

    .stButton > button {
        width: 100%;
        white-space: normal;
        height: auto;
        padding: 0.6rem 1rem;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.5rem;
            padding-right: 0.5rem;
        }
        h1 {
            font-size: 1.6rem !important;
        }
        h2 {
            font-size: 1.3rem !important;
        }
        h3 {
            font-size: 1.1rem !important;
        }
        [data-testid="column"] {
            min-width: 45% !important;
        }
    }
</style>
""", unsafe_allow_html=True)
# --- 1. LOAD MODEL FROM PKL ---
@st.cache_resource
def load_model():
    if os.path.exists('model.pkl'):
        return joblib.load('model.pkl')

    st.warning("model.pkl not found, training model on the fly (takes a while)...")

    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    if os.path.exists('AmazonSalesFinal.xlsx'):
        df = pd.read_excel('AmazonSalesFinal.xlsx')
        df = df.dropna(subset=['ship-city'])
        success_status = ['Shipped', 'Shipped - Delivered to Buyer', 'Shipped - Picked Up']
        df_model = df[df['Status'].isin(['Cancelled'] + success_status)].copy()
        df_model['is_churn'] = (df_model['Status'] == 'Cancelled').astype(int)
        df_model['is_b2b'] = df_model['B2B'].astype(int)
        X = df_model[['Fulfilment', 'ship-service-level', 'Category', 'Size', 'is_b2b']]
        y = df_model['is_churn']
    else:
        data = {
            'Fulfilment': ['Merchant'] * 100 + ['Amazon'] * 100,
            'ship-service-level': ['Standard'] * 100 + ['Expedited'] * 100,
            'Category': ['kurta'] * 50 + ['Set'] * 50 + ['Top'] * 50 + ['Saree'] * 50,
            'Size': ['XS'] * 50 + ['S'] * 50 + ['M'] * 50 + ['L'] * 50,
            'is_b2b': [0] * 180 + [1] * 20,
            'is_churn': [1] * 30 + [0] * 70 + [1] * 15 + [0] * 85,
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

# --- 2. AUTO-MAPPING FOR HR FILES (Bulk Upload) ---
def clean_hr_file(df):
    """Let HR files with different column names still be readable"""
    df.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns]

    mapping = {
        'fulfilment': 'Fulfilment', 'fulfilled_by': 'Fulfilment', 'fulfilledby': 'Fulfilment', 'pemenuhan': 'Fulfilment',
        'ship_service_level': 'ship-service-level', 'shipservicelevel': 'ship-service-level',
        'shipping': 'ship-service-level', 'service_level': 'ship-service-level', 'ship_service': 'ship-service-level',
        'category': 'Category', 'product_category': 'Category', 'kategori': 'Category', 'productcategory': 'Category',
        'size': 'Size', 'ukuran': 'Size',
        'b2b': 'is_b2b', 'is_b2b': 'is_b2b', 'is_b2b_order': 'is_b2b', 'business': 'is_b2b',
        'order_id': 'Order_ID', 'orderid': 'Order_ID', 'id': 'Order_ID', 'order': 'Order_ID'
    }
    df = df.rename(columns=mapping)

    if 'Fulfilment' not in df.columns:
        df['Fulfilment'] = 'Merchant'
        st.warning("Fulfilment column not found, assumed 'Merchant'.")
    if 'ship-service-level' not in df.columns:
        df['ship-service-level'] = 'Standard'
        st.warning("Ship Service column not found, assumed 'Standard'.")
    if 'Category' not in df.columns:
        df['Category'] = 'Set'
    if 'Size' not in df.columns:
        df['Size'] = 'M'
    if 'is_b2b' not in df.columns:
        df['is_b2b'] = 0

    df['is_b2b'] = df['is_b2b'].astype(str).str.lower().map({
        'true': 1, 'yes': 1, '1': 1, '1.0': 1, 'b2b': 1,
        'false': 0, 'no': 0, '0': 0, '0.0': 0, 'b2c': 0
    }).fillna(0).astype(int)

    df['Fulfilment'] = df['Fulfilment'].astype(str).str.strip().str.title()
    df['Fulfilment'] = df['Fulfilment'].replace({'Fba': 'Amazon', 'Fbm': 'Merchant'})
    return df

def add_action(proba, fulfilment, ship, size):
    if fulfilment == "Merchant" and ship == "Standard" and size == "XS":
        return "VERY HIGH - WhatsApp within 1 Hour"
    if proba >= 0.5:
        return "HIGH - WhatsApp Confirmation"
    if proba >= 0.3:
        return "MEDIUM - Automated WhatsApp"
    return "LOW - Process Normally"

# --- 3. UI ---
st.set_page_config(page_title="Amazon Churn Prediction", page_icon=" ", layout="wide")
st.title("Amazon Order - Churn Prediction")
st.markdown("**Predict which orders will be Cancelled, before they are shipped.**")
st.divider()

tab1, tab2 = st.tabs(["Single Order Check", "Bulk Upload (1000 Orders)"])

# TAB 1 - SINGLE
with tab1:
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
            action = "WhatsApp customer within 1 hour to confirm Size and Address. Do not ship before confirmation."
            st.error(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
        elif proba >= 0.5:
            risk_label = "HIGH RISK"
            action = "Prioritize CS confirmation. Call / WhatsApp customer before processing."
            st.warning(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
        elif proba >= 0.3:
            risk_label = "MEDIUM RISK"
            action = "Send automated WhatsApp confirmation. Monitor order."
            st.warning(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")
        else:
            risk_label = "LOW RISK"
            action = "Safe to process normally. No extra action needed."
            st.success(f"{risk_label} - Churn Probability: {proba_pct:.1f}%")

        st.progress(min(int(proba_pct), 100))
        st.info(f"**Recommended Action:** {action}")

        with st.expander("Why is this risky? (Click To Detail)"):
            st.write(f"- **Fulfilment:** {fulfilment} has churn rate {18.74 if fulfilment == 'Merchant' else 12.85}% (from EDA)")
            st.write(f"- **Size:** {size} - XS has highest churn at 17.01%")
            st.write(f"- **Model:** Logistic Regression, AUC 0.5705, Recall 42.43%")
            st.write("- **Note:** Model uses only Pre-Order features, no leakage. Amount / Qty / Courier excluded.")

# TAB 2 - BULK UPLOAD
with tab2:
    st.subheader("Upload with Formatted File (CSV / Excel)")
    st.markdown("No need to worry about format. This app automatically reads columns with similar names.")

    template = pd.DataFrame([
        {'Fulfilment': 'Merchant', 'ship-service-level': 'Standard', 'Category': 'Set', 'Size': 'XS', 'B2B': 'FALSE', 'Order_ID': 'ORD-001'},
        {'Fulfilment': 'Amazon', 'ship-service-level': 'Expedited', 'Category': 'kurta', 'Size': 'M', 'B2B': 'FALSE', 'Order_ID': 'ORD-002'},
        {'Fulfilment': 'Merchant', 'ship-service-level': 'Standard', 'Category': 'Saree', 'Size': 'S', 'B2B': 'TRUE', 'Order_ID': 'ORD-003'},
    ])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        template.to_excel(writer, index=False, sheet_name='Template')
    st.download_button("Download Template Excel", data=buf.getvalue(), file_name="Template_Order_HR.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    uploaded = st.file_uploader("Upload CSV or Excel file here", type=["csv", "xlsx", "xls"])

    if uploaded is not None:
        try:
            if uploaded.name.endswith('.csv'):
                df_hr = pd.read_csv(uploaded)
            else:
                df_hr = pd.read_excel(uploaded)

            st.write(f"File loaded: **{len(df_hr)}** orders. Preview:")
            st.dataframe(df_hr.head(5))

            if st.button("Process All Orders", type="primary"):
                df_clean = clean_hr_file(df_hr.copy())
                X_hr = df_clean[['Fulfilment', 'ship-service-level', 'Category', 'Size', 'is_b2b']]
                probas = model.predict_proba(X_hr)[:, 1]
                df_clean['Churn_Probability_%'] = (probas * 100).round(1)
                df_clean['Risk_Level'] = pd.cut(probas, bins=[-0.01, 0.3, 0.5, 1.0], labels=['LOW', 'MEDIUM', 'HIGH'])
                mask_very_high = (df_clean['Fulfilment'] == 'Merchant') & (df_clean['ship-service-level'] == 'Standard') & (df_clean['Size'] == 'XS')
                df_clean.loc[mask_very_high, 'Risk_Level'] = 'VERY HIGH'
                df_clean['Recommended_Action'] = [add_action(p, f, s, sz) for p, f, s, sz in zip(probas, df_clean['Fulfilment'], df_clean['ship-service-level'], df_clean['Size'])]
                df_result = df_clean.sort_values('Churn_Probability_%', ascending=False)

                st.divider()
                st.subheader("Results - Summary for HR")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Orders", len(df_result))
                c2.metric("VERY HIGH", (df_result['Risk_Level'] == 'VERY HIGH').sum())
                c3.metric("HIGH", (df_result['Risk_Level'] == 'HIGH').sum())
                c4.metric("Needs WhatsApp ASAP", ((df_result['Risk_Level'] == 'VERY HIGH') | (df_result['Risk_Level'] == 'HIGH')).sum())

                st.dataframe(df_result)

                buf2 = io.BytesIO()
                with pd.ExcelWriter(buf2, engine='openpyxl') as writer:
                    df_result.to_excel(writer, index=False, sheet_name='Prediction_Results')
                st.download_button("Download Results Excel (Give to CS Team)", data=buf2.getvalue(), file_name="Churn_Prediction_Results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                st.success("Done! The result file is ready to download and can be used directly by the CS team for WhatsApp follow-up.")
        except Exception as e:
            st.error(f"Failed to read file. Error: {e}")
            st.info("Try downloading the Template above, fill in that template, then upload again.")

st.divider()
st.markdown("### Model Performance")
col_a, col_b, col_c = st.columns(3)
col_a.metric("AUC", "0.5705")
col_b.metric("Recall (Churn)", "42.43%")
col_c.metric("Churn Rate", "14.56%")
st.caption("Model: Logistic Regression (class_weight='balanced') | Loaded from model.pkl | Data: 125,848 orders | Leakage features (Amount, Qty, Courier) excluded.")
st.markdown(
    '<p style="color: white; font-size: 14px;">Eko Rachmat Satriyo | GitHub: '
    '<a href="https://github.com/142Eko/amazonsaleschurn/tree/main" '
    'style="color: red; text-decoration: none;">Link</a></p>',
    unsafe_allow_html=True
)
