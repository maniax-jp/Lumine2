"""Command-line entry point: python steer.py COMMAND [arguments] (same as lumine2-steer)."""

import sys

from lumine2_client.steer_cli import main


if __name__ == "__main__":
    sys.exit(main())
