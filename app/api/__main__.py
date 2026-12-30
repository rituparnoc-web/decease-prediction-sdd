"""Run the local playground server: python -m app.api"""

from __future__ import annotations

import argparse

import uvicorn

from app.api.main import DEFAULT_ALLOWED_HOSTS, create_app

LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Disease Classification Research Playground (local, research use only).")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind. Defaults to localhost only.")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    parser.add_argument("--no-warmup", action="store_true", help="Skip pre-loading BRFSS reference data at startup.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    allowed_hosts = DEFAULT_ALLOWED_HOSTS
    if args.host not in LOOPBACK_HOSTS:
        print(f"WARNING: binding to {args.host} exposes this research tool beyond this computer.")
        allowed_hosts = (*DEFAULT_ALLOWED_HOSTS, args.host)

    application = create_app(allowed_hosts=allowed_hosts, warm_up=not args.no_warmup)
    print(f"Research Playground: http://{args.host}:{args.port}  (research use only; not a clinical tool)")
    uvicorn.run(application, host=args.host, port=args.port, access_log=False, log_level="info")


if __name__ == "__main__":
    main()
