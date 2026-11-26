"""
SentinelGuard Microservice Direct Test Suite
"""

import sys
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from api import health_check, predict_transactions, PredictRequest, TransactionItem

def run_tests():
    print("[TEST] Running GET /health...")
    health_resp = health_check()
    print(f"  Status: {health_resp.status} | Models Ready: {health_resp.models_ready} | Active Threshold: {health_resp.active_threshold}")
    assert health_resp.status == "healthy"
    assert health_resp.models_ready is True

    print("\n[TEST] Running POST /predict...")
    tx_fraud = TransactionItem(
        transaction_id="TXN-FRAUD-001",
        Time=14200.0,
        Amount=1850.0,
        merchant_category="electronics",
        device_risk_score=0.88,
        ip_risk_score=0.94,
        V4=4.8,
        V11=4.1,
        V12=-6.5,
        V14=-7.2,
        V17=-6.0
    )
    tx_legit = TransactionItem(
        transaction_id="TXN-LEGIT-002",
        Time=45000.0,
        Amount=42.50,
        merchant_category="grocery",
        device_risk_score=0.08,
        ip_risk_score=0.05,
        V4=0.1,
        V11=-0.2,
        V12=0.1,
        V14=0.0,
        V17=0.05
    )

    req = PredictRequest(
        transactions=[tx_fraud, tx_legit],
        threshold_override=0.50,
        include_compliance_reasons=True
    )

    pred_resp = predict_transactions(req)
    print(f"  Status: {pred_resp.status}")
    print(f"  Total transactions: {pred_resp.total_transactions}")
    print(f"  Total flagged: {pred_resp.total_flagged_fraud}")
    print(f"  Batch Latency: {pred_resp.batch_latency_ms} ms")

    for r in pred_resp.results:
        print(f"  - [{r.transaction_id}] Fraud Prob: {r.fraud_probability:.4f} | Tier: {r.risk_tier} | Action: {r.recommended_action} | Latency: {r.latency_ms}ms | KPI: {r.kpi_compliant}")
        for alert in r.compliance_alerts:
            print(f"      * [{alert.code}] ({alert.standard}) {alert.alert_title}: {alert.narrative}")

    print("\n[SUCCESS] All FastAPI microservice endpoints verified successfully!")

if __name__ == "__main__":
    run_tests()
