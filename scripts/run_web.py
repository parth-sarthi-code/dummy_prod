#!/usr/bin/env python3
"""Launch the compact dummy_prod FactIndic Web UI."""

from __future__ import annotations

import argparse
from dotenv import load_dotenv
import uvicorn


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run dummy_prod FactIndic server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    uvicorn.run("dummy_prod.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
