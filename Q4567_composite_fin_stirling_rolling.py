"""
Run Questions 4–7 in sequence. Each question lives in its own file:
  Q4_composite_fin.py
  Q5_dimensionless_composite_fin.py
  Q6_stirling_engine.py
  Q7_rolling_sheet.py
"""
from pathlib import Path
import runpy

_FILES = (
    "Q4_composite_fin.py",
    "Q5_dimensionless_composite_fin.py",
    "Q6_stirling_engine.py",
    "Q7_rolling_sheet.py",
)

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name in _FILES:
        runpy.run_path(str(here / name), run_name="__main__")
    print("\n✓ Questions 4–7 complete.")
