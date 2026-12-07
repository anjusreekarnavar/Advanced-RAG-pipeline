import pytest
from fastapi.testclient import TestClient
from main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:

        yield test_client

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["indexed_chunks"] > 0
def test_search(client):

    response = client.post(
        "/search",
        json={
            "question": "How many days can employees work remotely?",
            "strategy": "hybrid",
            "top_k": 3
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["results"]) > 0

    assert data["results"][0]["filename"] == (
        "remote_work_policy.txt"
    )

def test_invalid_request(client):

    response = client.post(
        "/search",
        json={
            "question": "Hi",
            "top_k": -5
        }
    )


    assert response.status_code == 422

def test_metadata_filter(client):

    response = client.post(
        "/search",
        json={
            "question": "How does NeRF use volume rendering?",
            "filename": "pdfdocument.pdf",
            "top_k": 3
        }
    )

    assert response.status_code == 200

    results = response.json()["results"]

    assert len(results) > 0

    for result in results:

        assert result["filename"] == "pdfdocument.pdf"

def test_list_documents(client):

    response = client.get("/documents")

    assert response.status_code == 200

    documents = response.json()

    filenames = [
        document["filename"]
        for document in documents
    ]

    assert "remote_work_policy.txt" in filenames

def test_query(client):

    response = client.post(
        "/query",
        json={
            "question": "How many days can employees work remotely?",
            "strategy": "hybrid"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data["answer"], str)

    assert len(data["answer"]) > 0

    assert isinstance(data["sources"], list)