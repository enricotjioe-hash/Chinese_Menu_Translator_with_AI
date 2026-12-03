"""Scan the bundled sample photos and save them as library seeds.

    python scripts/make_seeds.py            # only photos without a seed yet
    python scripts/make_seeds.py --force    # rescan everything

Each seed is library_seed/<photo stem>.json = {"restaurant", "result"}. The app
imports them into the saved-menus library on first start, so the demo and a
fresh deployment can open every sample instantly.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from menu_vision.library import SAMPLE_RESTAURANTS as RESTAURANTS  # noqa: E402
from menu_vision.pipeline import scan_menu  # noqa: E402

force = "--force" in sys.argv
for name, restaurant in RESTAURANTS.items():
    out = ROOT / "library_seed" / (Path(name).stem + ".json")
    if out.exists() and not force:
        continue
    result = scan_menu(ROOT / name)
    failed = any("failed" in w.lower() for w in result.warnings) or not result.items
    print(f"{name}: {len(result.items)} dishes, {result.metrics.get('total_ms', 0)/1000:.0f}s"
          + ("  FAILED - not saved" if failed else ""), flush=True)
    if failed:
        continue
    result.source = name
    out.write_text(json.dumps({"restaurant": restaurant, "result": result.model_dump()},
                              ensure_ascii=False, indent=1), encoding="utf-8")
