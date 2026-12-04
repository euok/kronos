"""Deprecated launcher for the retired Flask operator interface."""


def main() -> int:
    print(
        "The legacy Flask UI is deprecated and disabled. "
        "Use console/README.md for the paper/replay operations console."
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
