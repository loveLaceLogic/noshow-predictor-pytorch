from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

PATIENT = {
    "gender": "F",
    "age": 45,
    "neighbourhood": "JARDIM DA PENHA",
    "scheduled_day": "2016-04-29T10:00:00",
    "appointment_day": "2016-05-10T00:00:00",
    "scholarship": 0,
    "hypertension": 0,
    "diabetes": 0,
    "alcoholism": 0,
    "handicap": 0,
    "sms_received": 0,
}


def get_risk(patient):
    response = client.post("/predict", json=patient)
    assert response.status_code == 200
    return response.json()["risk_score"]


def test_risk_is_between_0_and_1():
    assert 0 <= get_risk(PATIENT) <= 1


def test_model_is_really_used():
    # Catches the old bug where every patient got the same fixed score
    other = {**PATIENT, "age": 19, "appointment_day": "2016-05-30T00:00:00"}
    assert get_risk(PATIENT) != get_risk(other)


def test_negative_age_is_rejected():
    response = client.post("/predict", json={**PATIENT, "age": -1})
    assert response.status_code == 422
