"""Daily Zerodha Kite login -> saves KITE_ACCESS_TOKEN into .env.

Usage:
  python scripts/kite_login.py              # prints + opens the login URL
  python scripts/kite_login.py "<url>"      # paste the full redirected URL (or just the request_token)
  python scripts/kite_login.py --check      # verify the saved token (profile + holdings)

Kite access tokens expire every day at ~6 AM, so run this once each morning.
"""
from __future__ import annotations

import sys
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv, set_key
import os

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
load_dotenv(ENV)
sys.path.insert(0, str(ROOT))

from broker.kite import KiteBroker  # noqa: E402

API_KEY = os.getenv("KITE_API_KEY")
API_SECRET = os.getenv("KITE_API_SECRET")


def check() -> None:
    broker = KiteBroker()
    p = broker._kite.profile()
    print(f"Connected as {p['user_name']} ({p['user_id']}), broker={p['broker']}")
    h = broker.holdings()
    print(f"Holdings: {len(h)}")
    for x in h[:10]:
        print(f"  {x.tradingsymbol:<15} qty={x.quantity:<6} avg={x.average_price:.2f}")


def main() -> None:
    if not (API_KEY and API_SECRET):
        sys.exit("KITE_API_KEY / KITE_API_SECRET missing in .env")
    args = sys.argv[1:]
    if args and args[0] == "--check":
        check()
        return
    if not args:
        url = KiteBroker.login_url(API_KEY)
        print("Log in here, then re-run this script with the URL you get redirected to:\n" + url)
        webbrowser.open(url)
        return
    raw = args[0]
    token = parse_qs(urlparse(raw).query).get("request_token", [raw])[0]
    access = KiteBroker.exchange_request_token(API_KEY, API_SECRET, token)
    set_key(str(ENV), "KITE_ACCESS_TOKEN", access, quote_mode="never")
    os.environ["KITE_ACCESS_TOKEN"] = access
    print("Access token saved to .env")
    check()


if __name__ == "__main__":
    main()
