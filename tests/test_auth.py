BODY = {"q": "hello", "thread_id": "t"}


def test_health_is_open(client):
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200


def test_query_requires_key(client):
    assert client.post("/query", json=BODY).status_code == 401


def test_query_rejects_wrong_key(client):
    assert client.post("/query", json=BODY, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_query_rejects_wrong_scheme(client):
    assert client.post("/query", json=BODY, headers={"Authorization": "Basic test-key"}).status_code == 401


def test_query_accepts_right_key(client):
    r = client.post("/query", json=BODY, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200 and r.json()["answer"] == "fake answer"


def test_graph_and_ready_require_key(client):
    assert client.get("/graph").status_code == 401
    assert client.get("/ready").status_code == 401


def test_response_carries_request_id(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert client.get("/health").headers["X-Request-ID"]            # generated when the caller sends none
