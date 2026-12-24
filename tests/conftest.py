import os

# Starlette's TestClient sends "Host: testserver"; the gateway accepts only loopback names by default.
os.environ.setdefault("APEX_ALLOWED_HOSTS", "testserver")
# Most tests are about something else. tests/test_auth.py turns sign-in on.
os.environ["APEX_AUTH"] = "off"
# A closed port. Tests must never send a request to an engine that runs on this computer.
os.environ["APEX_BACKEND_URL"] = "http://127.0.0.1:1"


def real_browser() -> bool:
    """Tests with a real browser start Edge, Chrome or Chromium many times, so they run only with APEX_TEST_BROWSER=1."""
    from apex_harness.browser import playwright_available

    return os.environ.get("APEX_TEST_BROWSER") == "1" and playwright_available()
