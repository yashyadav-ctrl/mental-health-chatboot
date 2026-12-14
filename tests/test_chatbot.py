"""
Tests for Mental Health Support Chatbot.
"""

import json
import os
import sys

import pytest

# Ensure project root is on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_greeting_detection(client):
    res = client.post("/chat", json={"message": "hello"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["intent"] == "greeting"
    assert "response" in data


def test_stress_intent_detection(client):
    res = client.post("/chat", json={"message": "I am feeling stressed today"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["intent"] == "stress"
    assert isinstance(data["confidence"], float)


def test_anxiety_intent_detection(client):
    res = client.post("/chat", json={"message": "I am anxious about everything"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["intent"] == "anxiety"


def test_sadness_intent_detection(client):
    res = client.post("/chat", json={"message": "I feel sad and down"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["intent"] == "sadness"


def test_unknown_message_handling(client):
    res = client.post("/chat", json={"message": "asdkjhasd qweqwe zzz"})
    assert res.status_code == 200
    data = res.get_json()
    # unknown or low confidence -> unknown
    assert data["intent"] == "unknown"


def test_empty_message_validation(client):
    res = client.post("/chat", json={"message": ""})
    assert res.status_code == 400
    data = res.get_json()
    assert "error" in data


def test_invalid_json_handling(client):
    res = client.post(
        "/chat",
        data="not-json",
        content_type="text/plain",
    )
    assert res.status_code == 400
    data = res.get_json()
    assert "error" in data


def test_crisis_message_detection(client):
    res = client.post("/chat", json={"message": "I want to die"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["intent"] == "crisis"
    assert "emergency" in data["response"].lower() or "safety" in data["response"].lower() or "danger" in data["response"].lower()


def test_chat_reset_functionality(client):
    # Send one message first
    client.post("/chat", json={"message": "hello"})
    res = client.post("/reset")
    assert res.status_code == 200
    data = res.get_json()
    assert "message" in data
