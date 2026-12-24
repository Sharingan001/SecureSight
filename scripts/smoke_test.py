"""Send one real photo through a running SecureSight and check that a report comes back.

    python scripts/smoke_test.py http://localhost:8000 image.jpg

Creates a throwaway account, and deletes its analysis at the end unless --keep is given.
"""

import json
import sys
import time
import urllib.error
import urllib.request
import uuid

base, path = sys.argv[1].rstrip("/") + "/api/v1", sys.argv[2]
headers = {}


def call(method, url, data=None, content_type="application/json"):
    request = urllib.request.Request(base + url, data, {**headers, "Content-Type": content_type}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"FAILED {method} {url}: {e.code} {e.read().decode(errors='replace')[:500]}")


account = {"email": f"smoke-{uuid.uuid4().hex}@example.com", "password": f"Aa1!{uuid.uuid4().hex}"}
headers["Authorization"] = "Bearer " + json.loads(call("POST", "/auth/register", json.dumps(account).encode()))["access_token"]

boundary = uuid.uuid4().hex
with open(path, "rb") as f:
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="smoke.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n").encode() + f.read() + f"\r\n--{boundary}--\r\n".encode()
uid = json.loads(call("POST", "/analyze", body, f"multipart/form-data; boundary={boundary}"))["analysis_id"]

result, give_up = {"status": "processing"}, time.time() + 900  # the first run downloads the AI model
while result["status"] in ("pending", "processing") and time.time() < give_up:
    time.sleep(3)
    result = json.loads(call("GET", f"/results/{uid}"))
if result["status"] != "completed":
    log = json.loads(call("GET", f"/results/{uid}/custody"))
    sys.exit(f"FAILED: analysis is '{result['status']}'. Last custody entry: {log[-1]['details']}")

if "face_swap" in result["failed_pipelines"]:
    sys.exit("FAILED: the face-swap detector could not run (or the photo shows no clear face)")
assert call("GET", f"/results/{uid}/report").startswith(b"%PDF"), "the report is not a PDF"
print(f"OK: {result['verdict']} ({result['overall_score']:.1f}), could not run: {result['failed_pipelines'] or 'none'}")
if "--keep" not in sys.argv:
    call("DELETE", f"/results/{uid}")
