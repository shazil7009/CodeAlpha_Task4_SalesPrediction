import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Page configuration
st.set_page_config(page_title="Sales Prediction", layout="wide")

# CSS - Dark mode and visibility fixes
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    h1, h2, h3, p, label, .stMarkdown, .stMetric { color: #ffffff !important; }
    [data-testid="stSidebar"] { background-color: #161616 !important; }
    </style>
    """, unsafe_allow_html=True)

st.title("📈 Sales Prediction Dashboard")
st.markdown("Developed as part of **CodeAlpha Data Science Internship** (Task 4)")
st.markdown("---")

@st.cache_data
def get_data():
    df = pd.read_csv("Advertising.csv")
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    return df

try:
    df = get_data()
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Sidebar
    st.sidebar.header("🕹️ Adjust Budgets")
    tv = st.sidebar.slider("TV", float(df['TV'].min()), float(df['TV'].max()), float(df['TV'].mean()))
    radio = st.sidebar.slider("Radio", float(df['Radio'].min()), float(df['Radio'].max()), float(df['Radio'].mean()))
    news = st.sidebar.slider("Newspaper", float(df['Newspaper'].min()), float(df['Newspaper'].max()), float(df['Newspaper'].mean()))
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.subheader("🔮 Live Prediction")
        pred = model.predict(np.array([[tv, radio, news]]))[0]
        
        st.markdown(f"""
            <div style="background-color: #1f2937; padding: 20px; border-radius: 10px; border: 1px solid #4b5563;">
                <h3 style="margin:0; color: #ffffff;">Predicted Sales</h3>
                <h1 style="color: #00ff00 !important; margin:0;">{pred:.2f} Units</h1>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("🎯 Model Accuracy")
        m1, m2 = st.columns(2)
        m1.metric("R² Score", f"{r2_score(y_test, model.predict(X_test))*100:.1f}%")
        m2.metric("MAE", f"{mean_absolute_error(y_test, model.predict(X_test)):.2f}")
    
    with col2:
        st.subheader("📊 Data Insights")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)

    st.markdown("---")
    
    # Updated text to English
    st.subheader("📋 Filtered Dataset View")
    st.write("Table is updating based on budget settings:")
    
    filtered_df = df[
        (df['TV'] >= tv - 20) & (df['TV'] <= tv + 20) &
        (df['Radio'] >= radio - 20) & (df['Radio'] <= radio + 20)
    ]
    
    st.dataframe(filtered_df, use_container_width=True)

except Exception as e:
    st.error(f"Error: {e}")