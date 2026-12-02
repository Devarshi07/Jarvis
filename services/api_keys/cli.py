"""Admin CLI for named API keys. Run via scripts/keys.sh.

  keys.sh list [--all] [--user EMAIL]       active keys (--all: also expired/revoked)
  keys.sh create EMAIL NAME [--expiry 90]   create a key for a user (prints it once)
  keys.sh revoke KEY_ID                     revoke one key (the 8-hex id, or llm_<id>_…)
  keys.sh revoke-user EMAIL                 revoke every key a user has
"""
from __future__ import annotations

import argparse
import sys
import time

import store


def when(t):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "-"


def user_or_die(email: str) -> dict:
    u = store.webui_user_by_email(email)
    if not u:
        sys.exit(f"no Open WebUI user with email {email!r}")
    return u


def main() -> None:
    p = argparse.ArgumentParser(prog="keys.sh", description="Manage named API keys")
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list"); ls.add_argument("--all", action="store_true"); ls.add_argument("--user")
    cr = sub.add_parser("create"); cr.add_argument("email"); cr.add_argument("name")
    cr.add_argument("--expiry", default="90", choices=list(store.EXPIRY_DAYS))
    rv = sub.add_parser("revoke"); rv.add_argument("key_id")
    ru = sub.add_parser("revoke-user"); ru.add_argument("email")
    a = p.parse_args()
    store.init()

    if a.cmd == "list":
        uid = user_or_die(a.user)["id"] if a.user else None
        keys = store.list_keys(uid, include_dead=a.all)
        users: dict[str, str] = {}
        print(f"{'ID':8}  {'OWNER':28}  {'NAME':20}  {'STATUS':8}  {'CREATED':16}  {'EXPIRES':16}  {'LAST USED':16}  USES")
        for k in keys:
            if k["user_id"] not in users:
                u = store.webui_user(k["user_id"])
                users[k["user_id"]] = u["email"] if u else "(deleted user)"
            print(f"{k['id']:8}  {users[k['user_id']][:28]:28}  {k['name'][:20]:20}  {k['status']:8}  {when(k['created_at']):16}  "
                  f"{when(k['expires_at']) if k['expires_at'] else 'never':16}  {when(k['last_used']):16}  {k['uses']}")
        if not keys:
            print("(none)")
    elif a.cmd == "create":
        u = user_or_die(a.email)
        try:
            key, row = store.create(u["id"], a.name, a.expiry)
        except store.KeyError_ as e:
            sys.exit(str(e))
        print(f"Created key {row['id']} \"{row['name']}\" for {u['email']} (expires {when(row['expires_at']) if row['expires_at'] else 'never'}).")
        print("Give it to the user now; it is not stored and can't be shown again:\n")
        print(key)
    elif a.cmd == "revoke":
        kid = a.key_id[4:12] if a.key_id.startswith("llm_") else a.key_id
        print(f"revoked {kid}" if store.revoke(kid, "admin-cli") else f"no active key with id {kid!r}")
    elif a.cmd == "revoke-user":
        u = user_or_die(a.email)
        print(f"revoked {store.revoke_user(u['id'], 'admin-cli')} key(s) for {u['email']}")


if __name__ == "__main__":
    main()
