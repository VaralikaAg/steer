"""`steer mcp` (or `python -m steer mcp`): the only CLI command so far."""
import sys


def main() -> None:
    if sys.argv[1:] != ["mcp"]:
        raise SystemExit("usage: steer mcp")
    from .mcp_server import main as mcp_main

    mcp_main()


if __name__ == "__main__":
    main()
