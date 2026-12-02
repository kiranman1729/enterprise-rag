AUTH = {"Authorization": "Bearer test-key"}
BODY = {"q": "hello", "thread_id": "t"}


def test_limit_is_enforced_with_retry_after(client):
    codes = [client.post("/query", json=BODY, headers=AUTH).status_code for _ in range(6)]   # limit is 5/minute
    assert codes == [200] * 5 + [429]
    r = client.post("/query", json=BODY, headers=AUTH)
    assert r.status_code == 429 and r.headers["Retry-After"] == "60"


def test_rejected_requests_do_not_use_up_the_limit(client):
    for _ in range(10):
        assert client.post("/query", json=BODY).status_code == 401      # no key
    assert client.post("/query", json=BODY, headers=AUTH).status_code == 200
