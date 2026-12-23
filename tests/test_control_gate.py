"""Controls and prompts: open to the router's own machine, to other computers only with the admin token."""
import router.config_admin as ca
from tests.test_config_admin import client  # noqa: F401 -- reused fixture

CONTROL = [("get", "/router/requests"), ("get", "/router/requests/x"), ("get", "/router/requests/x/stream"),
           ("post", "/router/requests/clear"), ("post", "/router/configurations/x/activate"),
           ("post", "/router/models/narrator/pin"), ("post", "/router/models/narrator/unpin"),
           ("post", "/router/models/narrator/unload")]


def _other_machine(monkeypatch):
    monkeypatch.setattr(ca, "LOOPBACK", {"127.0.0.1", "::1", "localhost"})      # the test client is "testclient"


def test_another_machine_is_refused_without_a_token(client, monkeypatch):
    c, _ = client
    _other_machine(monkeypatch)
    for method, url in CONTROL:
        assert getattr(c, method)(url).status_code == 403, url
    assert c.get("/api/tags").status_code == 200


def test_another_machine_gets_in_with_the_token_as_header_or_cookie(client, monkeypatch, tmp_path):
    c, p = client
    (tmp_path / "tok").write_text("s3cret\n")
    p.write_text(p.read_text() + f"\nadmin:\n  token_file: {tmp_path / 'tok'}\n")
    _other_machine(monkeypatch)
    assert c.get("/router/requests", headers={"X-Admin-Token": "nope"}).status_code == 403
    assert c.get("/router/requests", headers={"X-Admin-Token": "s3cret"}).status_code == 200
    c.cookies.set("admin_token", "s3cret")
    assert c.get("/router/requests").status_code == 200


def test_this_machine_needs_no_token_even_when_one_is_set(client, tmp_path):
    c, p = client
    (tmp_path / "tok").write_text("s3cret\n")
    p.write_text(p.read_text() + f"\nadmin:\n  token_file: {tmp_path / 'tok'}\n")
    assert c.get("/router/requests").status_code == 200
