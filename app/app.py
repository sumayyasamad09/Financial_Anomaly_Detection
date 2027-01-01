import joblib
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Financial Anomaly Detection",
    page_icon="💳",
    layout="wide"
)

# # --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    APP_DIR, "models", "adaboost_tuned.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# LOAD RESULTS
# --------------------------------------------------

@st.cache_data
def load_csv(filename):
    return pd.read_csv(
        os.path.join(APP_DIR, "outputs", filename)
    )

metrics_df = load_csv(
    "phase4_final_blind_test_metrics.csv"
)

temporal_df = load_csv(
    "phase4_all_models_temporal_comparison.csv"
)

drift_df = load_csv(
    "phase4_table_drift_psi_wasserstein.csv"
)

shap_df = load_csv(
    "phase4_shap_feature_importance.csv"
)

# --------------------------------------------------
# LOAD ALL MODELS AND VAE
# --------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "models")

MODEL_NAMES = [
    "random_forest",
    "adaboost",
    "xgboost",
    "lightgbm",
    "catboost",
    "stacking"
]

@st.cache_resource
def load_models():
    models = {}

    for name in MODEL_NAMES:
        path = os.path.join(
            MODEL_DIR, f"{name}_tuned.pkl"
        )
        models[name] = joblib.load(path)

    return models

loaded_models = load_models()

# VAE architecture
import torch
import torch.nn as nn

class VAE(nn.Module):

    def __init__(self, input_dim=17, latent_dim=4):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        reconstructed = self.decoder(mu)
        return reconstructed, mu, logvar


@st.cache_resource
def load_vae_assets():

    config = joblib.load(
        os.path.join(MODEL_DIR, "vae_config.pkl")
    )

    scaler = joblib.load(
        os.path.join(MODEL_DIR, "phase2_robust_scaler.pkl")
    )

    vae = VAE(
        input_dim=config["input_dim"],
        latent_dim=config["latent_dim"]
    )

    checkpoint = torch.load(
        os.path.join(MODEL_DIR, "vae_model.pth"),
        map_location="cpu",
        weights_only=True
    )

    vae.load_state_dict(checkpoint)
    vae.eval()

    return vae, scaler, config


vae, vae_scaler, vae_config = load_vae_assets()

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("💳 Financial Anomaly Detection System")


st.markdown(
    """
    ### Semi-Supervised Ensemble Framework

    **Evaluating Out-of-Distribution Temporal Robustness**

    This application demonstrates financial transaction
    anomaly detection using a Variational Autoencoder (VAE)
    and a CatBoost + XGBoost ensemble model.

    It also provides six-model performance comparison,
    temporal drift monitoring, batch transaction analysis,
    and Explainable AI using SHAP.
    """
)


st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Home",
        "Transaction Prediction",
        "Upload Transactions",
        "Model Comparison",
        "Temporal Analysis",
        "Drift Analysis",
        "Explainable AI (SHAP)"
    ]
)

# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Transactions", "14,007")
    col2.metric("Blind-Test Transactions", "5,993")
    col3.metric("Selected Model", "AdaBoost")

    st.subheader("Project Objectives")

    st.write(
        """
        - Detect unusual financial transactions.
        - Use semi-supervised learning with VAE pseudo-labels.
        - Evaluate multiple ensemble models.
        - Analyze temporal distribution drift.
        - Evaluate performance on unseen transactions.
        - Explain model predictions using SHAP.
        """
    )

    st.info(
        "The model produces anomaly-risk estimates. "
        "Its predictions are not confirmed fraud decisions."
    )

# --------------------------------------------------
# TRANSACTION PREDICTION
# --------------------------------------------------



elif page == "Transaction Prediction":

    st.header("Transaction Risk Prediction")
    st.write(
        "Evaluate transaction risk using the VAE anomaly detector "
        "and the CatBoost + XGBoost ensemble."
    )

    with st.form("transaction_form"):

        col1, col2 = st.columns(2)

        with col1:
            step = st.number_input("Transaction Step", 1, 718, 324)
            amount = st.number_input("Transaction Amount", min_value=0.01, value=10000.0)
            oldbalanceOrg = st.number_input("Old Sender Balance", min_value=0.0, value=20000.0)
            newbalanceOrig = st.number_input("New Sender Balance", min_value=0.0, value=10000.0)
            oldbalanceDest = st.number_input("Old Receiver Balance", min_value=0.0, value=5000.0)

        with col2:
            newbalanceDest = st.number_input("New Receiver Balance", min_value=0.0, value=15000.0)
            transaction_type = st.selectbox(
                "Transaction Type",
                ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
            )
            hour = st.slider("Hour of Transaction", 0, 23, 12)
            day_index = st.number_input("Day Index", 1, 30, 14)
            inter_time = st.number_input("Inter-Transaction Time", min_value=0.0, value=0.0)

        submitted = st.form_submit_button("Analyze Transaction Risk")

    if submitted:

        if amount <= 0:
            st.error("Transaction amount must be positive.")

        else:
            try:
                # 1. FEATURE ENGINEERING

                origin_change = oldbalanceOrg - newbalanceOrig
                destination_change = newbalanceDest - oldbalanceDest

                log_amount = np.log1p(amount)

                hour_sin = np.sin(2 * np.pi * hour / 24)
                hour_cos = np.cos(2 * np.pi * hour / 24)

                transaction_features = {
                    "step": step,
                    "oldbalanceOrg": oldbalanceOrg,
                    "newbalanceOrig": newbalanceOrig,
                    "oldbalanceDest": oldbalanceDest,
                    "newbalanceDest": newbalanceDest,
                    "day_index": day_index,
                    "origin_balance_change": origin_change,
                    "destination_balance_change": destination_change,
                    "log_amount": log_amount,
                    "inter_transaction_time": inter_time,
                    "hour_sin": hour_sin,
                    "hour_cos": hour_cos,
                    "type_CASH_IN": int(transaction_type == "CASH_IN"),
                    "type_CASH_OUT": int(transaction_type == "CASH_OUT"),
                    "type_DEBIT": int(transaction_type == "DEBIT"),
                    "type_PAYMENT": int(transaction_type == "PAYMENT"),
                    "type_TRANSFER": int(transaction_type == "TRANSFER")
                }

                feature_order = vae_config["feature_columns"]

                input_df = pd.DataFrame(
                    [[transaction_features[col] for col in feature_order]],
                    columns=feature_order
                )

                # 2. CATBOOST + XGBOOST ENSEMBLE

                cat_probability = loaded_models["catboost"].predict_proba(input_df)[0, 1]
                xgb_probability = loaded_models["xgboost"].predict_proba(input_df)[0, 1]

                ensemble_probability = np.mean([
                    cat_probability,
                    xgb_probability
                ])

                # 3. VAE PREPROCESSING

                numerical_columns = vae_config["numerical_columns"]

                vae_raw = {
                    "step": step,
                    "amount": amount,
                    "oldbalanceOrg": np.log1p(oldbalanceOrg),
                    "newbalanceOrig": np.log1p(newbalanceOrig),
                    "oldbalanceDest": np.log1p(oldbalanceDest),
                    "newbalanceDest": np.log1p(newbalanceDest),
                    "day_index": day_index,
                    "origin_balance_change": (
                        np.sign(origin_change) * np.log1p(abs(origin_change))
                    ),
                    "destination_balance_change": (
                        np.sign(destination_change) * np.log1p(abs(destination_change))
                    ),
                    "log_amount": log_amount,
                    "inter_transaction_time": inter_time
                }

                vae_numerical_df = pd.DataFrame(
                    [[vae_raw[col] for col in numerical_columns]],
                    columns=numerical_columns
                )

                scaled_values = vae_scaler.transform(vae_numerical_df)

                scaled_df = pd.DataFrame(
                    scaled_values,
                    columns=numerical_columns
                )

                vae_features = {}

                for col in feature_order:
                    if col in scaled_df.columns:
                        vae_features[col] = scaled_df.iloc[0][col]
                    else:
                        vae_features[col] = transaction_features[col]

                vae_input_df = pd.DataFrame(
                    [[vae_features[col] for col in feature_order]],
                    columns=feature_order
                )

                # 4. VAE ANOMALY SCORE

                vae_tensor = torch.tensor(
                    vae_input_df.values,
                    dtype=torch.float32
                )

                with torch.no_grad():
                    reconstructed, mu, logvar = vae(vae_tensor)

                    vae_score = torch.mean(
                        (vae_tensor - reconstructed) ** 2,
                        dim=1
                    ).item()

                vae_threshold = vae_config["threshold"]
                vae_anomaly = vae_score >= vae_threshold

                # 5. DISPLAY VAE RESULTS

                st.subheader("VAE Anomaly Detection")

                col1, col2 = st.columns(2)

                col1.metric("VAE Anomaly Score", f"{vae_score:.4f}")
                col2.metric("VAE Threshold", f"{vae_threshold:.4f}")

                st.progress(
                    float(np.clip(
                        vae_score / max(vae_threshold * 2, 1e-8),
                        0, 1
                    ))
                )

                if vae_anomaly:
                    st.warning("VAE Classification: Anomalous")
                else:
                    st.success("VAE Classification: Normal")

                st.divider()

                # 6. DISPLAY ENSEMBLE RESULTS

                st.subheader("Ensemble Prediction")

                col1, col2, col3 = st.columns(3)

                col1.metric("CatBoost Probability", f"{cat_probability * 100:.2f}%")
                col2.metric("XGBoost Probability", f"{xgb_probability * 100:.2f}%")
                col3.metric("Ensemble Consensus", f"{ensemble_probability * 100:.2f}%")

                st.progress(float(np.clip(ensemble_probability, 0, 1)))

                if ensemble_probability >= 0.5:
                    st.error("Ensemble Classification: Anomalous")
                else:
                    st.success("Ensemble Classification: Normal")

                st.caption(
                    "The ensemble uses equal-weight soft voting between "
                    "CatBoost and XGBoost with a 0.50 threshold. "
                    "The VAE score is a separate reconstruction-based "
                    "anomaly measure."
                )

                st.subheader("Transaction Features")
                st.dataframe(input_df)

            except Exception as e:
                st.error(f"Prediction failed: {e}")


#

# --------------------------------------------------
# UPLOAD TRANSACTIONS
# --------------------------------------------------

elif page == "Upload Transactions":

    st.header("Upload New Transaction Data")

    st.write(
        "Upload a CSV or JSON file to analyse multiple financial transactions."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV or JSON file",
        type=["csv", "json"]
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.endswith(".csv"):
                uploaded_df = pd.read_csv(uploaded_file)
            else:
                uploaded_df = pd.read_json(uploaded_file)

            st.success("File uploaded successfully!")

            st.subheader("Uploaded Transaction Data")
            st.dataframe(uploaded_df, use_container_width=True)

            st.metric("Total Transactions", len(uploaded_df))

            required_columns = [
                "step", "type", "amount",
                "oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest",
                "day_index", "hour",
                "inter_transaction_time"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in uploaded_df.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif st.button("Analyse Uploaded Transactions"):

                results = []

                with st.spinner("Analysing transactions..."):

                    for _, row in uploaded_df.iterrows():

                        origin_change = (
                            row["oldbalanceOrg"] -
                            row["newbalanceOrig"]
                        )

                        destination_change = (
                            row["newbalanceDest"] -
                            row["oldbalanceDest"]
                        )

                        log_amount = np.log1p(row["amount"])

                        hour_sin = np.sin(
                            2 * np.pi * row["hour"] / 24
                        )

                        hour_cos = np.cos(
                            2 * np.pi * row["hour"] / 24
                        )

                        transaction_features = {
                            "step": row["step"],
                            "oldbalanceOrg": row["oldbalanceOrg"],
                            "newbalanceOrig": row["newbalanceOrig"],
                            "oldbalanceDest": row["oldbalanceDest"],
                            "newbalanceDest": row["newbalanceDest"],
                            "day_index": row["day_index"],
                            "origin_balance_change": origin_change,
                            "destination_balance_change": destination_change,
                            "log_amount": log_amount,
                            "inter_transaction_time": row["inter_transaction_time"],
                            "hour_sin": hour_sin,
                            "hour_cos": hour_cos,
                            "type_CASH_IN": int(row["type"] == "CASH_IN"),
                            "type_CASH_OUT": int(row["type"] == "CASH_OUT"),
                            "type_DEBIT": int(row["type"] == "DEBIT"),
                            "type_PAYMENT": int(row["type"] == "PAYMENT"),
                            "type_TRANSFER": int(row["type"] == "TRANSFER")
                        }

                        feature_order = vae_config["feature_columns"]

                        input_df = pd.DataFrame(
                            [[transaction_features[c] for c in feature_order]],
                            columns=feature_order
                        )

                        # CatBoost + XGBoost predictions

                        cat_prob = loaded_models["catboost"].predict_proba(
                            input_df
                        )[0, 1]

                        xgb_prob = loaded_models["xgboost"].predict_proba(
                            input_df
                        )[0, 1]

                        ensemble_prob = np.mean([cat_prob, xgb_prob])

                        # VAE preprocessing

                        numerical_columns = vae_config["numerical_columns"]

                        vae_raw = {
                            "step": row["step"],
                            "amount": row["amount"],
                            "oldbalanceOrg": np.log1p(row["oldbalanceOrg"]),
                            "newbalanceOrig": np.log1p(row["newbalanceOrig"]),
                            "oldbalanceDest": np.log1p(row["oldbalanceDest"]),
                            "newbalanceDest": np.log1p(row["newbalanceDest"]),
                            "day_index": row["day_index"],
                            "origin_balance_change": (
                                np.sign(origin_change) *
                                np.log1p(abs(origin_change))
                            ),
                            "destination_balance_change": (
                                np.sign(destination_change) *
                                np.log1p(abs(destination_change))
                            ),
                            "log_amount": log_amount,
                            "inter_transaction_time": row["inter_transaction_time"]
                        }

                        vae_numerical_df = pd.DataFrame(
                            [[vae_raw[c] for c in numerical_columns]],
                            columns=numerical_columns
                        )

                        scaled_values = vae_scaler.transform(
                            vae_numerical_df
                        )

                        scaled_df = pd.DataFrame(
                            scaled_values,
                            columns=numerical_columns
                        )

                        vae_features = {}

                        for col in feature_order:
                            if col in scaled_df.columns:
                                vae_features[col] = scaled_df.iloc[0][col]
                            else:
                                vae_features[col] = transaction_features[col]

                        vae_input = torch.tensor(
                            [[vae_features[c] for c in feature_order]],
                            dtype=torch.float32
                        )

                        with torch.no_grad():
                            reconstructed, mu, logvar = vae(vae_input)

                            vae_score = torch.mean(
                                (vae_input - reconstructed) ** 2,
                                dim=1
                            ).item()

                        vae_anomaly = (
                            vae_score >= vae_config["threshold"]
                        )

                        results.append({
                            "VAE Score": vae_score,
                            "VAE Classification": (
                                "Anomalous" if vae_anomaly else "Normal"
                            ),
                            "CatBoost Probability": cat_prob,
                            "XGBoost Probability": xgb_prob,
                            "Ensemble Probability": ensemble_prob,
                            "Ensemble Classification": (
                                "Anomalous"
                                if ensemble_prob >= 0.5
                                else "Normal"
                            )
                        })

                results_df = pd.DataFrame(results)

                final_df = pd.concat(
                    [
                        uploaded_df.reset_index(drop=True),
                        results_df
                    ],
                    axis=1
                )

                st.success("Transaction analysis completed!")

                st.subheader("Batch Prediction Results")

                st.dataframe(
                    final_df,
                    use_container_width=True
                )

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Transactions",
                    len(final_df)
                )

                col2.metric(
                    "VAE Anomalies",
                    int((final_df["VAE Classification"] == "Anomalous").sum())
                )

                col3.metric(
                    "Ensemble Anomalies",
                    int((final_df["Ensemble Classification"] == "Anomalous").sum())
                )

                csv_data = final_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="transaction_prediction_results.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Transaction analysis failed: {e}")


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.header("Six-Model Performance Comparison")

    st.dataframe(
        metrics_df,
        use_container_width=True
    )

    st.subheader("Performance Metrics")

    metric_column = st.selectbox(
        "Select Metric",
        [
            "PR-AUC",
            "ROC-AUC",
            "Recall",
            "Precision",
            "F1",
            "Accuracy"
        ]
    )

    if metric_column in metrics_df.columns:

        plot_df = metrics_df.set_index("Model")[
            metric_column
        ]

        st.bar_chart(plot_df)

# --------------------------------------------------
# TEMPORAL ANALYSIS
# --------------------------------------------------

elif page == "Temporal Analysis":

    st.header("Temporal Performance Analysis")

    st.write(
        "Comparison of model performance across Q2, Q3 and Q4."
    )

    st.dataframe(
        temporal_df,
        use_container_width=True
    )

    if "PR-AUC" in temporal_df.columns:

        st.subheader("Temporal PR-AUC Comparison")

        chart_data = temporal_df.pivot(
            index="temporal_period",
            columns="model",
            values="PR-AUC"
        )

        st.line_chart(chart_data)

# --------------------------------------------------
# DRIFT ANALYSIS
# --------------------------------------------------


# --------------------------------------------------
# DRIFT ANALYSIS
# --------------------------------------------------

elif page == "Drift Analysis":

    st.header("Interactive Temporal Drift Monitoring")

    st.write(
        "Monitor feature distribution changes between "
        "the training data (Q1-Q2) and blind test data (Q3-Q4)."
    )

    PSI_THRESHOLD = 0.25

    # Ensure numeric values
    drift_df["PSI"] = pd.to_numeric(
        drift_df["PSI"], errors="coerce"
    )

    drift_df["Wasserstein_Distance"] = pd.to_numeric(
        drift_df["Wasserstein_Distance"], errors="coerce"
    )

    # Drift summary
    high_drift = drift_df[
        drift_df["PSI"] > PSI_THRESHOLD
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Features",
        len(drift_df)
    )

    col2.metric(
        "High Drift Features",
        len(high_drift)
    )

    col3.metric(
        "PSI Threshold",
        PSI_THRESHOLD
    )

    st.divider()

    # PSI alerts
    st.subheader("Feature Drift Alerts")

    if not high_drift.empty:

        st.error(
            f"{len(high_drift)} feature(s) show significant "
            "distribution shift (PSI > 0.25)."
        )

        for _, row in high_drift.iterrows():

            st.warning(
                f"{row['Feature']}: PSI = {row['PSI']:.4f}"
            )

    else:
        st.success(
            "No significant feature drift detected."
        )

    st.divider()

    # Feature-wise PSI chart
    st.subheader("Population Stability Index (PSI)")

    psi_chart = drift_df.set_index("Feature")[
        ["PSI"]
    ]

    st.bar_chart(psi_chart)

    st.caption(
        "PSI above 0.25 indicates significant distribution shift."
    )

    st.divider()

    # Wasserstein chart
    st.subheader("Wasserstein Distance")

    wasserstein_chart = drift_df.set_index("Feature")[
        ["Wasserstein_Distance"]
    ]

    st.bar_chart(wasserstein_chart)

    st.divider()

    # Detailed table
    st.subheader("Detailed Drift Statistics")

    st.dataframe(
        drift_df.sort_values(
            "PSI",
            ascending=False
        ),
        use_container_width=True
    )

    st.divider()

    st.subheader("Drift Interpretation")

    st.write(
        """
        - Step and day_index show significant temporal distribution shift.
        - The remaining listed features show relatively low PSI values.
        - High PSI indicates that the feature distribution has changed
          between the training and blind-test periods.
        - Drift monitoring helps identify potential challenges
          for out-of-distribution model performance.
        """
    )

# --------------------------------------------------
# EXPLAINABLE AI
# --------------------------------------------------

elif page == "Explainable AI (SHAP)":

    st.header("Explainable AI - SHAP Analysis")

    st.write(
        "Global feature importance for the AdaBoost model."
    )

    st.dataframe(
        shap_df,
        use_container_width=True
    )

    image1 = os.path.join(
        APP_DIR,
        "figures",
        "phase4_figure13_shap_summary.png"
    )

    image2 = os.path.join(
        APP_DIR,
        "figures",
        "phase4_figure14_shap_importance.png"
    )

    st.subheader("SHAP Summary Plot")
    st.image(image1, use_container_width=True)

    st.subheader("SHAP Feature Importance")
    st.image(image2, use_container_width=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Final-Year Machine Learning Project | "
    "Financial Anomaly Detection | Phase 4"
)
