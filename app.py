import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    hinge_loss
)


#############################################################
# PAGE CONFIG
#############################################################

st.set_page_config(
    page_title="Logistic Regression System",
    layout="wide"
)

st.title("📊 Automatic Logistic Regression System")

st.write("""
Upload any CSV dataset.

The system automatically:

✔ Performs EDA

✔ Removes duplicate rows

✔ Handles missing values

✔ Encodes categorical variables

✔ Scales data

✔ Trains Logistic Regression

✔ Shows metrics

✔ Calculates Hinge Loss
""")


#############################################################
# DATASET SOURCE
#############################################################

st.sidebar.header(
    "Dataset Source"
)

dataset_option=st.sidebar.radio(
    "Choose Dataset Source",
    [
        "Upload Dataset",
        "Use Existing Dataset"
    ]
)

df=None


#############################################################
# UPLOAD DATASET
#############################################################

if dataset_option=="Upload Dataset":

    uploaded_file=st.file_uploader(
        "Upload CSV Dataset",
        type=["csv"]
    )

    if uploaded_file:

        df=pd.read_csv(
            uploaded_file
        )


#############################################################
# EXISTING DATASET
#############################################################

else:

    folder="data"

    dataset_files=[]

    if os.path.exists(folder):

        dataset_files=[

            file for file in os.listdir(folder)

            if file.endswith(".csv")
        ]

    if len(dataset_files)>0:

        selected=st.selectbox(
            "Choose Dataset",
            dataset_files
        )

        df=pd.read_csv(
            os.path.join(
                folder,
                selected
            )
        )

    else:

        st.warning(
            "No datasets found inside data folder"
        )


#############################################################
# MAIN
#############################################################

if df is not None:

    st.header(
        "Dataset Preview"
    )

    st.dataframe(
        df.head()
    )


#############################################################

    st.header(
        "Dataset Information"
    )

    c1,c2=st.columns(2)

    with c1:

        st.write(
            f"Rows: {df.shape[0]}"
        )

        st.write(
            f"Columns: {df.shape[1]}"
        )

    with c2:

        st.write(
            "Missing Values"
        )

        st.dataframe(
            df.isnull().sum()
        )


#############################################################

    st.header(
        "Statistical Summary"
    )

    st.dataframe(
        df.describe()
    )


#############################################################

    st.header(
        "Correlation Heatmap"
    )

    numeric_df=df.select_dtypes(
        include=np.number
    )

    if len(
        numeric_df.columns
    )>1:

        fig,ax=plt.subplots(
            figsize=(10,8)
        )

        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(
            fig
        )


#############################################################

    target=st.selectbox(
        "Select Target Column",
        df.columns
    )


#############################################################

    if st.button(
        "Train Model"
    ):

        data=df.copy()


#############################################################
# REMOVE DUPLICATES
#############################################################

        before=data.shape[0]

        data=data.drop_duplicates()

        after=data.shape[0]

        st.success(
            f"Removed {before-after} duplicate rows"
        )


#############################################################
# MISSING VALUES BEFORE
#############################################################

        st.subheader(
            "Missing Values Before Cleaning"
        )

        missing_before=data.isnull().sum()

        st.dataframe(
            missing_before[
                missing_before>0
            ]
        )


#############################################################
# HANDLE MISSING VALUES
#############################################################

        numeric_columns=data.select_dtypes(
            include=np.number
        ).columns

        categorical_columns=data.select_dtypes(
            include=["object"]
        ).columns


        for col in numeric_columns:

            data[col]=data[col].fillna(
                data[col].median()
            )


        for col in categorical_columns:

            data[col]=data[col].fillna(
                data[col].mode()[0]
            )


#############################################################
# MISSING VALUES AFTER
#############################################################

        st.subheader(
            "Missing Values After Cleaning"
        )

        st.dataframe(
            data.isnull().sum()
        )


#############################################################

        X=data.drop(
            target,
            axis=1
        )

        y=data[target]


#############################################################
# ENCODING X
#############################################################

        encoded=[]

        categorical=X.select_dtypes(
            include=["object"]
        ).columns


        for col in categorical:

            encoder=LabelEncoder()

            X[col]=encoder.fit_transform(
                X[col].astype(str)
            )

            encoded.append(
                col
            )


        if len(encoded)>0:

            st.success(
                f"Encoded Columns: {encoded}"
            )

        else:

            st.info(
                "No categorical columns found"
            )


#############################################################
# ENCODE TARGET
#############################################################

        target_encoder=LabelEncoder()

        y=target_encoder.fit_transform(
            y.astype(str)
        )


#############################################################
# SCALE DATA
#############################################################

        scaler=StandardScaler()

        X=scaler.fit_transform(
            X
        )


#############################################################
# SPLIT DATA
#############################################################

        X_train,X_test,y_train,y_test=(

            train_test_split(

                X,
                y,
                test_size=0.2,
                random_state=42
            )

        )


#############################################################
# MODEL
#############################################################

        model=LogisticRegression(
            max_iter=1000
        )

        model.fit(
            X_train,
            y_train
        )


#############################################################
# PREDICTIONS
#############################################################

        predictions=model.predict(
            X_test
        )


#############################################################
# METRICS
#############################################################

        accuracy=accuracy_score(
            y_test,
            predictions
        )

        precision=precision_score(
            y_test,
            predictions,
            average='weighted'
        )

        recall=recall_score(
            y_test,
            predictions,
            average='weighted'
        )

        f1=f1_score(
            y_test,
            predictions,
            average='weighted'
        )


#############################################################
# HINGE LOSS
#############################################################

        decision_scores=model.decision_function(
            X_test
        )

        try:

            loss=hinge_loss(
                y_test,
                decision_scores
            )

        except:

            loss=0


#############################################################
# SHOW METRICS
#############################################################

        st.header(
            "Model Performance"
        )

        a,b,c,d,e=st.columns(5)

        a.metric(
            "Accuracy",
            f"{accuracy*100:.2f}%"
        )

        b.metric(
            "Precision",
            round(
                precision,
                4
            )
        )

        c.metric(
            "Recall",
            round(
                recall,
                4
            )
        )

        d.metric(
            "F1 Score",
            round(
                f1,
                4
            )
        )

        e.metric(
            "Hinge Loss",
            round(
                loss,
                4
            )
        )


#############################################################
# CONFUSION MATRIX
#############################################################

        st.header(
            "Confusion Matrix"
        )

        fig2,ax2=plt.subplots()

        cm=confusion_matrix(
            y_test,
            predictions
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=ax2
        )

        ax2.set_xlabel(
            "Predicted"
        )

        ax2.set_ylabel(
            "Actual"
        )

        st.pyplot(
            fig2
        )


#############################################################
# FEATURE IMPORTANCE
#############################################################

        st.header(
            "Feature Importance"
        )

        importance=pd.DataFrame({

            "Feature":
            data.drop(
                target,
                axis=1
            ).columns,

            "Coefficient":
            model.coef_[0]

        })

        importance=importance.sort_values(
            by="Coefficient",
            ascending=False
        )

        st.bar_chart(
            importance.set_index(
                "Feature"
            )
        )