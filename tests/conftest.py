import os

# Starlette's TestClient sends "Host: testserver"; the gateway accepts only loopback names by default.
os.environ.setdefault("APEX_ALLOWED_HOSTS", "testserver")
# Most tests are about something else. tests/test_auth.py turns sign-in on.
os.environ["APEX_AUTH"] = "off"
# A closed port. Tests must never send a request to an engine that runs on this computer.
os.environ["APEX_BACKEND_URL"] = "http://127.0.0.1:1"
