"""Final evaluation: menu reading + meal recommendations.

    python evaluation/evaluate.py reading          # grade the saved scans (no API)
    python evaluation/evaluate.py plans            # 8 menus x 5 diners, code-only plans (no API)
    python evaluation/evaluate.py plans --review   # same, plus the AI review (API, ~30 min)
    python evaluation/evaluate.py feedback         # does "Not again" change the plan? (no API)

Inputs: the final scans in library_seed/ (one per sample photo, made by
scripts/make_seeds.py with the final pipeline) and the hand-written
answer_key.json. Outputs: evaluation/results/*.json and *.csv, and a summary
printed to the terminal. Re-runnable and resumable: AI reviews already saved
in results/reviews.jsonl are not asked again.
"""

from __future__ import annotations

import csv
import dataclasses
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from menu_vision.config import Settings  # noqa: E402
from menu_vision.llm import OpenAICompatibleClient  # noqa: E402
from menu_vision.models import MenuResult  # noqa: E402
from menu_vision.preferences import TasteProfile, event_from_item  # noqa: E402
from menu_vision.recommend import build_plan  # noqa: E402
from menu_vision.review import check_meal, review_plan  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEEDS = ROOT / "library_seed"
KEY = json.loads((HERE / "answer_key.json").read_text(encoding="utf-8"))

# Five realistic diners. Budgets are for the whole table.
PERSONAS: dict[str, TasteProfile] = {
    "solo_tight": TasteProfile(party_size=1, budget_total=20, spice_tolerance=1),
    "four_friends_mild": TasteProfile(party_size=4, budget_total=80, spice_tolerance=1),
    "vegetarian_pair": TasteProfile(party_size=2, budget_total=60, spice_tolerance=2,
                                    vegetarian_only=True),
    "peanut_allergy": TasteProfile(party_size=2, budget_total=60, spice_tolerance=1,
                                   avoid_allergens=("peanut", "shellfish")),
    "halal_trio": TasteProfile(party_size=3, budget_total=90, spice_tolerance=2,
                               dietary_notes="halal, no pork"),
}
CHECKS = ["valid dishes", "budget", "restrictions", "typed notes", "spice", "party size"]


def load_menus() -> dict[str, MenuResult]:
    menus = {}
    for path in sorted(SEEDS.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        menus[path.stem] = MenuResult.model_validate(data["result"])
    return menus


# --------------------------------------------------------------------------- #
# 1. Reading accuracy (same method as the interim report)
# --------------------------------------------------------------------------- #
def _norm(name: str) -> str:
    return re.sub(r"\s", "", name).replace("（", "(").replace("）", ")").replace("蜜", "密")


def grade_reading(truth: dict, items) -> tuple[int, int, int, int]:
    names = {_norm(n): p for n, p in truth.items()}
    found = prices_ok = 0
    used: set[str] = set()
    for item in items:
        n = _norm(item.cn)
        match = (n if n in names else next((t for t in names if n.startswith(t)), None)
                 or next(iter(difflib.get_close_matches(n, names, 1, 0.75)), None))
        if match is None or match in used:
            continue
        used.add(match)
        found += 1
        if names[match] is not None and item.price_value == names[match]:
            prices_ok += 1
    priced = sum(p is not None for p in truth.values())
    return found, prices_ok, priced, len(items) - found


def reading() -> None:
    rows = []
    for stem, result in load_menus().items():
        truth = KEY[stem]["dishes"]
        found, ok, priced, extra = grade_reading(truth, result.items)
        fact = result.metrics.get("fact_check", {})
        rows.append({
            "photo": stem, "dishes": len(truth), "found": found, "priced": priced,
            "prices_ok": ok, "false_items": extra,
            "seconds": round(result.metrics.get("total_ms", 0) / 1000),
            "menu_notes": len(result.notes),
            "fact_corrections": fact.get("corrections", 0),
            "fact_confirmed": fact.get("confirmed", 0),
            "ai_guesses": fact.get("guesses", 0),
        })
    _write("reading", rows)
    total = lambda k: sum(r[k] for r in rows)  # noqa: E731
    secs = sorted(r["seconds"] for r in rows)
    print(f"Reading: {total('found')}/{total('dishes')} dishes, {total('prices_ok')}/"
          f"{total('priced')} prices, {total('false_items')} false items, median "
          f"{secs[len(secs) // 2]} s, {total('menu_notes')} menu notes, "
          f"{total('fact_corrections')} fact corrections over {len(rows)} menus")


# --------------------------------------------------------------------------- #
# 2. Recommendations: code-only vs code + AI review
# --------------------------------------------------------------------------- #
def variety_ok(ids, result: MenuResult) -> bool:
    """Not all one category, when the menu and the meal size allow more."""
    by_id = {i.id: i for i in result.items}
    cats_menu = {(i.dish.category or "").lower() for i in result.items if i.dish.category}
    cats_plan = {(by_id[i].dish.category or "").lower() for i in ids if i in by_id}
    need = min(2, len(cats_menu), len(ids))
    return len(cats_plan) >= need


def _review_client() -> OpenAICompatibleClient:
    settings = Settings.from_env()
    return OpenAICompatibleClient(dataclasses.replace(settings, llm_json_mode=False))


def plans(with_review: bool) -> None:
    menus = load_menus()
    done: dict[tuple[str, str], dict] = {}
    log = OUT / "reviews.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[(row["menu"], row["persona"])] = row
    client = _review_client() if with_review else None

    rows = []
    for stem, result in menus.items():
        for persona, profile in PERSONAS.items():
            plan = build_plan(result.items, profile).plan
            ids = [slot.item_id for slot in plan.slots]
            base = check_meal(ids, result.items, profile)
            row = {"menu": stem, "persona": persona, "plan_ids": ids,
                   "plan_total": base.total, "plan_pass": base.passed,
                   "plan_variety": variety_ok(ids, result),
                   **{f"plan_{c}": base.by_name().get(c) for c in CHECKS}}
            if with_review:
                key = (stem, persona)
                if key not in done:
                    out = review_plan(plan, result.items, profile, client,
                                      menu_notes=result.notes)
                    final = list(out.proposed_ids) if out.accepted else ids
                    final_check = check_meal(final, result.items, profile)
                    done[key] = {
                        "menu": stem, "persona": persona, "verdict": out.verdict,
                        "accepted": out.accepted, "attempts": out.attempts,
                        "seconds": round(out.ms / 1000, 1), "reason": out.reason,
                        "final_ids": final, "final_total": final_check.total,
                        "final_pass": final_check.passed,
                        "final_variety": variety_ok(final, result),
                        **{f"final_{c}": final_check.by_name().get(c) for c in CHECKS},
                        "log": out.log,
                    }
                    OUT.mkdir(exist_ok=True)
                    with log.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(done[key], ensure_ascii=False) + "\n")
                    print(f"  {stem} / {persona}: {out.verdict} "
                          f"({'accepted' if out.accepted else 'kept rule plan'}) "
                          f"{done[key]['seconds']}s", flush=True)
                row.update({k: v for k, v in done[key].items() if k not in ("menu", "persona")})
            rows.append(row)
    _write("plans_review" if with_review else "plans", rows)

    n = len(rows)
    print(f"\nMeals graded: {n} ({len(menus)} menus x {len(PERSONAS)} diners)")
    for check in CHECKS + ["variety"]:
        key = "variety" if check == "variety" else check
        plan_ok = sum(bool(r[f"plan_{key}"]) for r in rows)
        line = f"  {check:<14} code-only {plan_ok}/{n}"
        if with_review:
            final_ok = sum(bool(r.get(f"final_{key}")) for r in rows)
            line += f"   with AI review {final_ok}/{n}"
        print(line)
    print(f"  {'ALL CHECKS':<14} code-only {sum(r['plan_pass'] for r in rows)}/{n}"
          + (f"   with AI review {sum(bool(r.get('final_pass')) for r in rows)}/{n}"
             if with_review else ""))
    if with_review:
        verdicts = {}
        for r in rows:
            verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        retried = sum(1 for r in rows if r.get("attempts", 0) > 1)
        secs = sorted(r["seconds"] for r in rows if r.get("seconds"))
        print(f"  AI verdicts: {verdicts}; needed a second try after code rejection: "
              f"{retried}; median review time {secs[len(secs) // 2] if secs else '-'} s")


# --------------------------------------------------------------------------- #
# 3. Feedback loop
# --------------------------------------------------------------------------- #
def feedback() -> None:
    rows = []
    for stem, result in load_menus().items():
        for persona, profile in PERSONAS.items():
            first = build_plan(result.items, profile).plan
            if not first.slots:
                continue
            target = next(i for i in result.items if i.id == first.slots[0].item_id)
            events = [event_from_item(target, "dislike")]
            after = build_plan(result.items, profile, events).plan
            gone = target.id not in {s.item_id for s in after.slots}
            rows.append({"menu": stem, "persona": persona, "disliked": target.cn,
                         "left_plan": gone, "plan_size_after": len(after.slots)})
    _write("feedback", rows)
    print(f"Feedback: the disliked dish left the next plan in "
          f"{sum(r['left_plan'] for r in rows)}/{len(rows)} cases")


def _write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    if rows:
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "reading"
    if command == "reading":
        reading()
    elif command == "plans":
        plans("--review" in sys.argv)
    elif command == "feedback":
        feedback()
    else:
        sys.exit(__doc__)
