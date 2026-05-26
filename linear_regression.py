import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ----------------------------------------
# PAGE CONFIG
# ----------------------------------------

st.set_page_config(
    page_title="Linear Regression",
    page_icon="🏠",
    layout="wide"
)

# ----------------------------------------
# CUSTOM CSS
# ----------------------------------------

st.markdown("""
<style>

[data-testid="stSidebar"]{
background-color:#222831;
}

[data-testid="stSidebar"] *{
color:white;
}

.main-title{
background:linear-gradient(
90deg,
#4A00E0,
#8E2DE2
);

padding:25px;
border-radius:15px;
text-align:center;
color:white;
margin-bottom:25px;
}

.metric-card{

padding:20px;
border-radius:15px;
box-shadow:0px 0px 10px rgba(0,0,0,0.2);
text-align:center;
margin:10px;
}

.prediction-box{

background:#f0f2f6;
padding:25px;
border-radius:15px;
text-align:center;
font-size:28px;
font-weight:bold;

}

</style>
""",unsafe_allow_html=True)

# ----------------------------------------
# HEADER
# ----------------------------------------

st.markdown("""
<div class='main-title'>
<h1>🏠 Linear Regression</h1>
<h3>California Housing Price Prediction System</h3>
</div>
""",unsafe_allow_html=True)

# ----------------------------------------
# LOAD MODEL
# ----------------------------------------

model=pickle.load(
open("model.pkl","rb")
)

scaler=pickle.load(
open("scaler.pkl","rb")
)

# ----------------------------------------
# LOAD DATA
# ----------------------------------------

housing=fetch_california_housing()

df=pd.DataFrame(
housing.data,
columns=housing.feature_names
)

df["Price"]=housing.target

# ----------------------------------------
# SIDEBAR
# ----------------------------------------

st.sidebar.image(
"https://cdn-icons-png.flaticon.com/512/1040/1040230.png",
width=120
)

st.sidebar.title(
"Navigation"
)

page=st.sidebar.radio(
"",
[
"🏠 Dashboard",
"📊 EDA",
"📈 Model Evaluation",
"💰 Prediction"
]
)

# ========================================
# DASHBOARD
# ========================================

if page=="🏠 Dashboard":

    st.subheader(
    "Dataset Overview"
    )

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
    "Rows",
    df.shape[0]
    )

    c2.metric(
    "Columns",
    df.shape[1]
    )

    c3.metric(
    "Features",
    len(df.columns)-1
    )

    c4.metric(
    "Target",
    "Price"
    )

    st.write("")

    st.subheader(
    "Dataset Preview"
    )

    st.dataframe(
    df.head()
    )

    st.subheader(
    "Statistical Summary"
    )

    st.write(
    df.describe()
    )


# ========================================
# EDA
# ========================================

elif page=="📊 EDA":

    st.subheader(
    "Exploratory Data Analysis"
    )

    tab1,tab2=st.tabs(
    [
    "Distribution",
    "Correlation"
    ]
    )

    with tab1:

        feature=st.selectbox(
        "Select Feature",
        df.columns[:-1]
        )

        fig,ax=plt.subplots()

        ax.hist(
        df[feature],
        bins=30
        )

        ax.set_title(
        feature
        )

        st.pyplot(fig)

    with tab2:

        corr=df.corr()

        fig,ax=plt.subplots(
        figsize=(10,8)
        )

        c=ax.imshow(
        corr
        )

        plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
        )

        plt.yticks(
        range(len(corr.columns)),
        corr.columns
        )

        plt.colorbar(c)

        st.pyplot(fig)

# ========================================
# MODEL EVALUATION
# ========================================

elif page=="📈 Model Evaluation":

    X=df.drop(
    "Price",
    axis=1
    )

    y=df["Price"]

    X_train,X_test,y_train,y_test=(
    train_test_split(
    X,
    y,
    test_size=.2,
    random_state=42
    )
    )

    X_test=scaler.transform(
    X_test
    )

    pred=model.predict(
    X_test
    )

    mae=mean_absolute_error(
    y_test,
    pred
    )

    mse=mean_squared_error(
    y_test,
    pred
    )

    rmse=np.sqrt(
    mse
    )

    r2=r2_score(
    y_test,
    pred
    )

    a,b,c,d=st.columns(4)

    a.metric(
    "MAE",
    round(mae,3)
    )

    b.metric(
    "MSE",
    round(mse,3)
    )

    c.metric(
    "RMSE",
    round(rmse,3)
    )

    d.metric(
    "R² Score",
    round(r2,3)
    )

    st.subheader(
    "Actual vs Predicted"
    )

    fig,ax=plt.subplots()

    ax.scatter(
    y_test,
    pred
    )

    ax.set_xlabel(
    "Actual"
    )

    ax.set_ylabel(
    "Predicted"
    )

    st.pyplot(fig)

# ========================================
# PREDICTION
# ========================================

elif page=="💰 Prediction":

    st.subheader(
    "Enter House Details"
    )

    c1,c2=st.columns(2)

    with c1:

        MedInc=st.slider(
        "Median Income",
        0.0,
        15.0,
        3.0
        )

        HouseAge=st.slider(
        "House Age",
        1,
        50,
        20
        )

        AveRooms=st.slider(
        "Average Rooms",
        1.0,
        15.0,
        5.0
        )

        AveBedrms=st.slider(
        "Average Bedrooms",
        1.0,
        5.0,
        1.0
        )

    with c2:

        Population=st.slider(
        "Population",
        0,
        5000,
        1000
        )

        AveOccup=st.slider(
        "Average Occupancy",
        0.0,
        10.0,
        3.0
        )

        Latitude=st.slider(
        "Latitude",
        32.0,
        42.0,
        35.0
        )

        Longitude = st.slider(
    "Longitude",
    -125.0,
    -114.0,
    -120.0
)

    if st.button(
    "Predict Price"
    ):

        data=np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
        ]])

        scaled=scaler.transform(
        data
        )

        prediction=model.predict(
        scaled
        )

        st.markdown(
        f"""
        <div class='prediction-box'>

        Predicted Price:<br>
        ${prediction[0]*100000:.2f}

        </div>
        """,
        unsafe_allow_html=True
        )

        st.balloons()