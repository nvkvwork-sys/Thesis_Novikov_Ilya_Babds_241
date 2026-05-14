import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_get_results_returns_csv(client):
    response = client.get("/results")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    lines = response.text.strip().split("\n")
    assert len(lines) > 1
    header = lines[0]
    assert "pred_roas_d7_d1" in header


def test_get_metrics_returns_json(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "ridge" in data


def test_get_features_returns_json(client):
    response = client.get("/features")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)


def test_post_predict_with_csv(client):
    csv_content = (
        "impressions,clicks,installs,spend,cpm,cpc,ctr,cvr,cpi,"
        "retention_d1,sessions_d1,tutorial_completions,"
        "iap_revenue_d1,ad_revenue_d1,"
        "channel,game,country,platform,bid_strategy,"
        "day_of_week,is_weekend,month\n"
        "50000,700,50,250.0,5.0,0.36,0.014,0.071,5.0,"
        "0.32,130,35,"
        "3.5,1.8,"
        "google,puzzle_blast,US,ios,target_cpa,"
        "2,0,1\n"
    )
    response = client.post(
        "/predict/all",
        files={"file": ("test.csv", csv_content, "text/csv")},
        params={"model": "ridge"},
    )
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    lines = response.text.strip().split("\n")
    assert "pred_roas_d7" in lines[0]


def test_get_traffic_light(client):
    response = client.get("/traffic-light")
    assert response.status_code == 200
    data = response.json()
    assert "green" in data
    assert "yellow" in data


def test_predictions_have_traffic_light_signals(client):
    csv_content = (
        "impressions,clicks,installs,spend,cpm,cpc,ctr,cvr,cpi,"
        "retention_d1,sessions_d1,tutorial_completions,"
        "iap_revenue_d1,ad_revenue_d1,"
        "channel,game,country,platform,bid_strategy,"
        "day_of_week,is_weekend,month\n"
        "50000,700,50,250.0,5.0,0.36,0.014,0.071,5.0,"
        "0.32,130,35,"
        "3.5,1.8,"
        "google,puzzle_blast,US,ios,target_cpa,"
        "2,0,1\n"
    )
    response = client.post(
        "/predict/all",
        files={"file": ("test.csv", csv_content, "text/csv")},
        params={"cutoff": "d1"},
    )
    assert response.status_code == 200
    lines = response.text.strip().split("\n")
    assert "pred_roas_d7_signal" in lines[0]
    assert "pred_roas_d30_signal" in lines[0]
