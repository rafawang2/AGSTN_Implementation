"""Backward-compatible entry point for the linear/IDW repair pipeline.

Use repair_air_quality.py for new commands. The original command now follows
config.json: short gaps use linear interpolation and long gaps use IDW.
"""

from repair_air_quality import main


if __name__ == "__main__":
    raise SystemExit(main())
