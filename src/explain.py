"""
SentinelGuard - Explainability Layer & Compliance Engine
========================================================
Enterprise Explainable AI (XAI) using SHAP (SHapley Additive exPlanations)
and regulatory compliance mapping (PSD2 RTS, PCI-DSS v4.0, FCRA Adverse Action).
Generates:
1. Global beeswarm summary & feature importance ranking plots saved to assets/.
2. Per-transaction local waterfall diagnostic figures.
3. Top risk contributor tables with directional vectors.
4. PSD2 / PCI-DSS compliance reason-code mapper translating SHAP drivers into plain-English alerts.
"""

import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import shap

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
GLOBAL_SUMMARY_PLOT = os.path.join(ASSETS_DIR, "shap_summary.png")
GLOBAL_BAR_PLOT = os.path.join(ASSETS_DIR, "shap_feature_importance.png")

# Regulatory Framework Reason Code Mappings
COMPLIANCE_DICTIONARY = {
    "device_risk_score": {
        "code": "PSD2-SCA-001",
        "standard": "PSD2 RTS Article 18 (Device Integrity & Fingerprint)",
        "alert_title": "Device Integrity Anomaly",
        "narrative": "Client device fingerprint divergence detected: High risk of automated browser emulation, session hijacking, or untrusted hardware.",
        "mandated_action": "Trigger Mandatory Step-Up SCA (FIDO2 / Biometric Token)"
    },
    "ip_risk_score": {
        "code": "PCI-DSS-REQ10-002",
        "standard": "PCI-DSS v4.0 Req 10.4.1 (Origin Network Logging & Auditing)",
        "alert_title": "Anomalous Network Origin",
        "narrative": "Origin IP risk index exceeds safety threshold: Connection routed through anonymizing VPN, Tor exit node, or blacklisted datacenter proxy.",
        "mandated_action": "Geographic Verification & Secondary SMS Challenge"
    },
    "autoencoder_error": {
        "code": "PSD2-TRA-003",
        "standard": "PSD2 RTS Article 18.2(c) (Cardholder Behavioral Pattern Anomaly)",
        "alert_title": "Unsupervised Behavioral Manifold Divergence",
        "narrative": "Deep Tabular Autoencoder reconstruction deficit: Transaction features deviate significantly from normal banking manifold (MSE anomaly).",
        "mandated_action": "Flag for Human Fraud Investigator Review"
    },
    "isolation_anomaly_score": {
        "code": "PCI-DSS-REQ11-004",
        "standard": "PCI-DSS v4.0 Req 11.4 (Automated Threat & Anomaly Isolation)",
        "alert_title": "Isolation Forest Outlier Signature",
        "narrative": "Non-parametric tree isolation flags transaction as isolated outlier in sparse hyperspace, characteristic of novel attack vectors.",
        "mandated_action": "Escalate to Fraud Operations Tier 2"
    },
    "V14": {
        "code": "FCRA-AAN-005",
        "standard": "FCRA § 615(a) & PCI-DSS Req 10.2 (Credential Security Vector)",
        "alert_title": "Credential & Identity Deflection",
        "narrative": "Severe negative deflection in latent credential component V14, historically correlated with stolen card details and account takeover.",
        "mandated_action": "Decline Transaction & Prompt Cardholder Verification"
    },
    "V12": {
        "code": "PSD2-TRA-006",
        "standard": "PSD2 RTS Article 18.2(a) (Transaction Velocity Vector)",
        "alert_title": "Velocity Discrepancy Vector",
        "narrative": "Significant deflection in velocity index V12, indicating abnormal transaction frequency or impossible physical travel velocity.",
        "mandated_action": "Block Authorization & Temporary Card Lock"
    },
    "V17": {
        "code": "PCI-DSS-REQ10-007",
        "standard": "PCI-DSS v4.0 Req 10.2.2 (Beneficiary Endpoint Risk)",
        "alert_title": "Beneficiary Risk Correlation",
        "narrative": "Anomalous shift in beneficiary component V17 indicates destination routing associated with high-risk payment processors.",
        "mandated_action": "Hold Settlement & Initiate AML Screening"
    },
    "V4": {
        "code": "PSD2-TRA-008",
        "standard": "PSD2 RTS Article 18.2(d) (Frequency Surge Vector)",
        "alert_title": "Frequency Surge Anomaly",
        "narrative": "Positive deflection in V4 component indicates sudden volume burst, typical of automated card-testing scripts.",
        "mandated_action": "Throttle Ingestion & Apply Rate Limit"
    },
    "V11": {
        "code": "PSD2-SCA-009",
        "standard": "PSD2 RTS Article 18.2(e) (Environmental Consistency)",
        "alert_title": "Client Environment Discrepancy",
        "narrative": "Elevation in V11 reflects client operating system and browser consistency mismatch during payment checkout.",
        "mandated_action": "Challenge with Out-of-Band Push Notification"
    },
    "log_amount_scaled": {
        "code": "PSD2-TRA-010",
        "standard": "PSD2 RTS Article 16 (Monetary Exemption Threshold)",
        "alert_title": "Monetary Value Outlier",
        "narrative": "Transaction amount exceeds standard statistical profile and TRA exemption limits, requiring cryptographic authentication.",
        "mandated_action": "Mandate Strong Customer Authentication (SCA)"
    },
    "merchant_category_code": {
        "code": "PSD2-TRA-011",
        "standard": "PSD2 RTS Article 18.2(b) (Merchant Category Risk Profile)",
        "alert_title": "High-Risk Merchant Channel",
        "narrative": "Transaction routed to merchant category with historically elevated chargeback and fraud incidence rates.",
        "mandated_action": "Apply Enhanced Fraud Monitoring Rules"
    },
    "sin_time": {
        "code": "PSD2-TRA-012",
        "standard": "PSD2 RTS Article 18.2(a) (Temporal Behavioral Pattern)",
        "alert_title": "Off-Hours Temporal Anomaly",
        "narrative": "Transaction initiated outside normal diurnal activity schedule for this account.",
        "mandated_action": "Send Real-Time Cardholder Confirmation SMS"
    },
    "cos_time": {
        "code": "PSD2-TRA-012",
        "standard": "PSD2 RTS Article 18.2(a) (Temporal Behavioral Pattern)",
        "alert_title": "Off-Hours Temporal Anomaly",
        "narrative": "Transaction initiated outside normal diurnal activity schedule for this account.",
        "mandated_action": "Send Real-Time Cardholder Confirmation SMS"
    }
}


def create_tree_explainer(model, background_data=None):
    """Initializes TreeExplainer for the trained Cost-Sensitive XGBoost classifier."""
    try:
        if background_data is not None:
            explainer = shap.TreeExplainer(model, data=background_data)
        else:
            explainer = shap.TreeExplainer(model)
        return explainer
    except Exception as e:
        print(f"[SentinelGuard XAI] TreeExplainer notice: {e}. Using standard TreeExplainer...")
        return shap.TreeExplainer(model)


def compute_shap_values(explainer, X: pd.DataFrame):
    """Computes SHAP Explanation object and raw SHAP matrix for input DataFrame."""
    explanation = explainer(X)
    return explanation


def generate_and_save_global_plots(explainer, X_sample: pd.DataFrame, output_dir: str = ASSETS_DIR) -> dict:
    """
    Generates and saves global SHAP visualizations:
    1. Beeswarm summary plot (feature value vs impact on log-odds)
    2. Bar plot of mean absolute SHAP feature importances
    Saved to output_dir (assets/) for repository documentation and UI caching.
    """
    os.makedirs(output_dir, exist_ok=True)
    explanation = explainer(X_sample)

    # 1. Global Beeswarm Summary Plot
    fig_summary, ax_summary = plt.subplots(figsize=(11, 7.5), dpi=150)
    shap.summary_plot(explanation.values, X_sample, show=False, max_display=15)
    plt.title("SentinelGuard: Global SHAP Feature Impact on Fraud Risk Log-Odds", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "shap_summary.png")
    fig_summary.savefig(summary_path, bbox_inches="tight", dpi=150)
    plt.close(fig_summary)
    print(f"[SentinelGuard XAI] Saved global SHAP summary plot to {summary_path}")

    # 2. Global Feature Importance Bar Plot
    fig_bar, ax_bar = plt.subplots(figsize=(10, 6.5), dpi=150)
    shap.summary_plot(explanation.values, X_sample, plot_type="bar", show=False, max_display=15)
    plt.title("SentinelGuard: Mean |SHAP| Feature Importance Ranking", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    bar_path = os.path.join(output_dir, "shap_feature_importance.png")
    fig_bar.savefig(bar_path, bbox_inches="tight", dpi=150)
    plt.close(fig_bar)
    print(f"[SentinelGuard XAI] Saved global SHAP bar plot to {bar_path}")

    return {
        "summary_plot_path": summary_path,
        "bar_plot_path": bar_path
    }


def generate_local_waterfall_plot(explainer, single_row: pd.DataFrame, max_display: int = 10):
    """
    Renders high-resolution SHAP waterfall diagnostic for an individual transaction.
    Returns matplotlib Figure object.
    """
    if len(single_row) != 1:
        raise ValueError(f"Expected single_row DataFrame with 1 row, got shape {single_row.shape}")

    explanation = explainer(single_row)
    single_explanation = explanation[0]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    shap.plots.waterfall(single_explanation, max_display=max_display, show=False)
    plt.title("Transaction Audit: Local SHAP Risk Decomposition", fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig


def get_top_risk_contributors(explainer, single_row: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
    """Extracts structured tabular breakdown of top positive and negative risk drivers."""
    if len(single_row) != 1:
        raise ValueError(f"Expected single_row DataFrame with 1 row, got shape {single_row.shape}")

    explanation = explainer(single_row)
    values = explanation.values[0]
    data = single_row.iloc[0].values
    features = single_row.columns.tolist()

    df_contrib = pd.DataFrame({
        "Feature": features,
        "Transaction Value": [round(float(v), 4) for v in data],
        "SHAP Impact (Log-Odds)": [round(float(v), 4) for v in values],
        "Abs Impact": np.abs(values)
    })

    df_contrib["Effect"] = np.where(
        df_contrib["SHAP Impact (Log-Odds)"] > 0,
        "🔴 Increases Fraud Risk",
        "🟢 Reduces Fraud Risk"
    )
    df_sorted = (
        df_contrib.sort_values(by="Abs Impact", ascending=False)
        .head(top_n)
        .drop(columns=["Abs Impact"])
        .reset_index(drop=True)
    )
    return df_sorted


def map_shap_to_compliance_alerts(df_contributors: pd.DataFrame, max_alerts: int = 4) -> list[dict]:
    """
    Translates top positive SHAP drivers into official PSD2 / PCI-DSS / FCRA
    compliance reason codes and plain-English narratives for regulatory audits.
    """
    alerts = []
    # Filter to features pushing risk higher (positive SHAP log-odds)
    risk_increasers = df_contributors[df_contributors["SHAP Impact (Log-Odds)"] > 0]

    for _, row in risk_increasers.iterrows():
        feat = row["Feature"]
        impact = row["SHAP Impact (Log-Odds)"]
        val = row["Transaction Value"]

        info = COMPLIANCE_DICTIONARY.get(feat, {
            "code": f"REG-XAI-{feat}",
            "standard": "Model Risk Governance (Fed SR 11-7)",
            "alert_title": f"Anomalous {feat} Variance",
            "narrative": f"Significant deviation observed in feature {feat} (value={val}, impact=+{impact:.2f} log-odds).",
            "mandated_action": "Standard Fraud Review"
        })

        alerts.append({
            "code": info["code"],
            "standard": info["standard"],
            "alert_title": info["alert_title"],
            "feature": feat,
            "feature_value": val,
            "shap_impact": impact,
            "narrative": info["narrative"],
            "mandated_action": info["mandated_action"]
        })

        if len(alerts) >= max_alerts:
            break

    # Default low-risk exemption if no positive fraud drivers
    if not alerts:
        alerts.append({
            "code": "PSD2-TRA-EXEMPT",
            "standard": "PSD2 RTS Article 16 (Low-Risk TRA Exemption)",
            "alert_title": "Transaction Risk Analysis Exemption",
            "feature": "None",
            "feature_value": 0.0,
            "shap_impact": 0.0,
            "narrative": "Transaction risk score falls within low-risk threshold tolerances. No significant fraud drivers detected.",
            "mandated_action": "Frictionless Auto-Approval"
        })

    return alerts
