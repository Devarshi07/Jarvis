"""itsdangerous helper for the parity test (run with envs/webui/bin/python, which has itsdangerous).

    sign_helper.py sign   <secret> <json-value> <timestamp>   -> prints a token signed at <timestamp>
    sign_helper.py verify <secret> <token> [max_age]          -> prints {"ok": ..., "value": ...}
"""
import json
import sys

import itsdangerous.timed as timed
from itsdangerous import BadData, URLSafeTimedSerializer

SALT = "llm-invite-v1"

if __name__ == "__main__":
    cmd, secret = sys.argv[1], sys.argv[2]
    if cmd == "sign":
        ts = int(sys.argv[4])
        timed.TimestampSigner.get_timestamp = lambda self: ts
        print(URLSafeTimedSerializer(secret, salt=SALT).dumps(json.loads(sys.argv[3])))
    else:
        max_age = int(sys.argv[4]) if len(sys.argv) > 4 else 3600
        try:
            print(json.dumps({"ok": True, "value": URLSafeTimedSerializer(secret, salt=SALT).loads(sys.argv[3], max_age=max_age)}))
        except BadData as e:
            print(json.dumps({"ok": False, "error": type(e).__name__}))
