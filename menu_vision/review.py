"""AI review of the meal plan, with the code re-checking anything it proposes.

`recommend.build_plan` picks a meal with rules and arithmetic. Rules cannot read
"no pork, halal" typed into a text box, or notice that four bowls of the same
soup is a dull dinner. So a language model reviews the plan and may propose a
different combination from the same menu - and then `check_meal` decides
whether that proposal is allowed to reach the user:

* every id exists on this menu and appears once,
* the priced total fits the budget,
* no dish breaks a hard restriction (avoided allergen the menu names,
  vegetarian-only),
* no dish clearly conflicts with a typed note ("no pork" and 叉烧),
* no dish is more than one level hotter than the stated tolerance,
* the number of dishes suits the party,
* the meal is not all one kind of dish when the menu offers more (added after
  the first evaluation: the AI review fixed every halal meal but made two meals
  less varied, because variety was not yet part of this check).

A proposal that fails is sent back once with the failures listed; if it fails
again it is rejected and the user keeps the rule-based plan. The model never
gets the last word on money or restrictions.

`check_meal` is also what the evaluation harness uses to grade plans.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

from .llm import LLMError, _extract_json
from .models import EnrichedItem, has_dish_facts
from .preferences import TasteProfile
from .recommend import MAX_DISHES, MealPlan, hard_exclusion
from .verify import meat_in

BUDGET_TOLERANCE = 0.5

# Typed-note keyword -> markers in a Chinese dish name that conflict with it.
# Deliberately narrow: only notes that say *not* to eat something count.
_NOTE_RULES: dict[str, tuple[str, ...]] = {
    "pork": ("猪", "排骨", "叉烧", "腊肠", "火腿", "肥肠", "猪肝", "五花", "回锅肉", "红烧肉", "梅花肉"),
    "beef": ("牛肉", "牛腩", "牛丸", "肥牛", "吊龙", "牛腱", "牛骨", "牛杂"),
    "chicken": ("鸡",),
    "fish": ("鱼",),
    "seafood": ("虾", "蟹", "贝", "蛤", "鱿鱼", "鱼"),
    "shrimp": ("虾",),
    "lamb": ("羊",),
    "mutton": ("羊",),
    "duck": ("鸭",),
}
_NEGATION = re.compile(
    r"(?:no|not|don'?t eat|do not eat|avoid|without|never|allergic to|can'?t eat)\s+"
    r"(?:any\s+)?([a-z]+)"
)


def note_restrictions(notes: str) -> set[str]:
    """Foods a typed note clearly rules out. 'halal' rules out pork."""
    text = (notes or "").lower()
    found: set[str] = set()
    for match in _NEGATION.finditer(text):
        word = match.group(1).rstrip("s")
        if word in _NOTE_RULES:
            found.add(word)
        if word in ("meat",):
            found.add("meat")
    if "halal" in text or "不吃猪" in text:
        found.add("pork")
    if "不吃牛" in text:
        found.add("beef")
    if "vegetarian" in text or "吃素" in text:
        found.add("meat")
    return found


def note_conflict(item: EnrichedItem, banned: set[str]) -> str | None:
    """Which typed restriction this dish's name or ingredients clash with."""
    name = item.cn.replace("牛奶", "")
    ingredients = " ".join(item.dish.ingredients).lower()
    for food in sorted(banned):
        if food == "meat":
            if meat_in(item.cn) or item.dish.vegetarian is False:
                return "meat"
            continue
        if any(marker in name for marker in _NOTE_RULES.get(food, ())):
            return food
        if food in ingredients:
            return food
    return None


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class MealCheck:
    checks: list[Check] = field(default_factory=list)
    total: float | None = None

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def failures(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]

    def by_name(self) -> dict[str, bool]:
        return {check.name: check.passed for check in self.checks}


def size_bounds(party_size: int) -> tuple[int, int]:
    """A sensible number of dishes for a table: half a dish each up to party+3."""
    party = max(1, party_size)
    return max(1, math.ceil(party / 2)), min(MAX_DISHES, party + 3)


def _category(item: EnrichedItem) -> str:
    return (item.dish.category or "").strip().lower()


def variety_ok(dish_ids: Sequence[int], items: Sequence[EnrichedItem],
               allowed: Sequence[EnrichedItem] | None = None) -> bool:
    """Not all one category, when the menu and the size of the meal allow more.

    `allowed` is the part of the menu this table may eat. A pork rice bowl does
    not count as "another kind of dish" for someone who wrote "no pork".
    """
    by_id = {item.id: item for item in items}
    on_menu = {_category(item) for item in (items if allowed is None else allowed)
               if _category(item)}
    in_meal = {_category(by_id[i]) for i in dish_ids if i in by_id and _category(by_id[i])}
    need = min(2, len(on_menu), len(set(dish_ids)))
    return len(in_meal) >= need


def check_meal(
    dish_ids: Sequence[int],
    items: Sequence[EnrichedItem],
    profile: TasteProfile,
) -> MealCheck:
    """Grade a set of dishes against the table. Pure arithmetic and rules."""
    by_id = {item.id: item for item in items}
    result = MealCheck()
    unknown = [i for i in dish_ids if i not in by_id]
    duplicates = len(dish_ids) != len(set(dish_ids))
    result.checks.append(Check(
        "valid dishes",
        not unknown and not duplicates and bool(dish_ids),
        "Every dish is on this menu once." if not unknown and not duplicates and dish_ids
        else f"Not on this menu: {unknown}" if unknown
        else "Empty plan" if not dish_ids else "A dish is listed twice.",
    ))
    chosen = [by_id[i] for i in dict.fromkeys(dish_ids) if i in by_id]

    prices = [item.price_value for item in chosen if item.price_value is not None]
    total = round(sum(prices), 2) if prices else None
    result.total = total
    budget = profile.budget_total if profile.budget_total else None
    if budget is None or total is None:
        result.checks.append(Check("budget", True, "No budget set or no prices to check."))
    else:
        ok = total <= budget + BUDGET_TOLERANCE
        result.checks.append(Check(
            "budget", ok,
            f"¥{total:g} of ¥{budget:g}." if ok else f"¥{total:g} is ¥{total - budget:g} over ¥{budget:g}.",
        ))

    broken = [(item, hard_exclusion(item, profile)) for item in chosen]
    broken = [(item, why) for item, why in broken if why]
    result.checks.append(Check(
        "restrictions", not broken,
        "No avoided allergen or meat (when vegetarian)." if not broken
        else "; ".join(f"{item.cn}: {why}" for item, why in broken),
    ))

    banned = note_restrictions(profile.dietary_notes)
    clashes = [(item, note_conflict(item, banned)) for item in chosen] if banned else []
    clashes = [(item, food) for item, food in clashes if food]
    result.checks.append(Check(
        "typed notes", not clashes,
        "Nothing clashes with your notes." if not clashes
        else "; ".join(f"{item.cn} has {food}" for item, food in clashes),
    ))

    hot = [
        item for item in chosen
        if has_dish_facts(item) and item.dish.spice_level > profile.spice_tolerance + 1
    ]
    result.checks.append(Check(
        "spice", not hot,
        "Nothing far above your spice level." if not hot
        else "Too spicy: " + ", ".join(item.cn for item in hot),
    ))

    allowed = [item for item in items if hard_exclusion(item, profile) is None]
    varied = variety_ok(list(dict.fromkeys(dish_ids)), items, allowed)
    kinds = sorted({_category(item) for item in chosen if _category(item)})
    result.checks.append(Check(
        "variety", varied,
        f"{len(kinds)} kinds of dish." if varied
        else f"Every dish is {kinds[0] if kinds else 'the same kind'}; this menu has more.",
    ))

    low, high = size_bounds(profile.party_size)
    count = len(chosen)
    ok = low <= count <= high
    result.checks.append(Check(
        "party size", ok,
        f"{count} dishes for {profile.party_size}." if ok
        else f"{count} dishes for {profile.party_size} (want {low}-{high}).",
    ))
    return result


# --------------------------------------------------------------------------- #
# The model's turn
# --------------------------------------------------------------------------- #
_SYSTEM = """\
You review a meal plan for a group of international students at a Chinese \
restaurant. The plan was built by rules; you check whether it actually suits \
this table, and if it does not, you propose a better set of dishes FROM THE \
SAME MENU.

Consider: the typed notes (e.g. "no pork", "halal"), the menu's own ordering \
rules, variety (not every dish the same thing), whether the amount feeds the \
group, spice tolerance, and the budget.

Hard rules:
- Use only dish ids from the MENU list. Each id at most once.
- Keep the total of priced dishes within the budget.
- Never include a dish whose allergens contain one the table avoids.
- If the plan is already good, keep it.

Reply with ONE JSON object only, no markdown:
{"verdict": "keep" or "change", "reason": "<one or two plain sentences for the \
students; name dishes by their Chinese or English name, never by id number>", \
"dish_ids": [ids of the full recommended meal]}
"""


def _menu_lines(items: Sequence[EnrichedItem]) -> str:
    lines = []
    for item in items:
        dish = item.dish
        lines.append(json.dumps({
            "id": item.id,
            "cn": item.cn,
            "en": dish.en,
            "price": item.price_value,
            "price_printed": item.price_raw,
            "category": dish.category,
            "spice": dish.spice_level if has_dish_facts(item) else None,
            "vegetarian": dish.vegetarian,
            "allergens": dish.allergens,
        }, ensure_ascii=False))
    return "\n".join(lines)


def _table(profile: TasteProfile) -> str:
    return json.dumps({
        "party_size": profile.party_size,
        "budget_total_cny": profile.budget_total,
        "spice_tolerance_0_to_3": profile.spice_tolerance,
        "vegetarian_only": profile.vegetarian_only,
        "avoid_allergens": list(profile.avoid_allergens),
        "typed_notes": profile.dietary_notes,
    }, ensure_ascii=False)


@dataclass
class ReviewOutcome:
    verdict: str  # "keep", "change", "rejected", "error"
    reason: str
    proposed_ids: tuple[int, ...] = ()
    accepted: bool = False
    check: MealCheck | None = None
    plan_check: MealCheck | None = None
    attempts: int = 0
    ms: float = 0.0
    log: list[str] = field(default_factory=list)


def _ask(client: Any, messages: list[dict[str, str]]) -> dict[str, Any]:
    raw = client.chat_text(messages)
    parsed = _extract_json(raw)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise LLMError("The review did not come back as one JSON object.")
    return parsed


def _ids(raw: Any) -> tuple[int, ...]:
    out: list[int] = []
    for value in raw if isinstance(raw, list) else []:
        try:
            out.append(int(value))
        except (TypeError, ValueError):
            continue
    return tuple(out)


def review_plan(
    plan: MealPlan,
    items: Sequence[EnrichedItem],
    profile: TasteProfile,
    client: Any,
    *,
    menu_notes: Sequence[dict[str, str]] = (),
    max_attempts: int = 2,
) -> ReviewOutcome:
    """Ask the model to review the plan; accept a change only if the code agrees."""
    started = perf_counter()
    current = tuple(slot.item_id for slot in plan.slots)
    plan_check = check_meal(current, items, profile)
    if client is None or not hasattr(client, "chat_text"):
        return ReviewOutcome("error", "No API key, so the AI review is unavailable.",
                             plan_check=plan_check)

    notes = "\n".join(f"- {n.get('cn', '')} ({n.get('en', '')})" for n in menu_notes) or "(none)"
    user = (
        f"TABLE:\n{_table(profile)}\n\nMENU RULES PRINTED ON THE MENU:\n{notes}\n\n"
        f"MENU (one dish per line):\n{_menu_lines(items)}\n\n"
        f"CURRENT PLAN dish_ids: {list(current)}\n"
        f"CODE CHECK OF CURRENT PLAN: "
        + "; ".join(f"{c.name}: {'ok' if c.passed else c.detail}" for c in plan_check.checks)
    )
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]
    outcome = ReviewOutcome("error", "", plan_check=plan_check)

    for attempt in range(1, max_attempts + 1):
        outcome.attempts = attempt
        try:
            reply = _ask(client, messages)
        except (LLMError, Exception) as exc:  # network, JSON, anything: keep the rule plan
            outcome.verdict, outcome.reason = "error", f"The AI review failed: {exc}"[:240]
            break
        verdict = str(reply.get("verdict", "")).strip().lower()
        reason = str(reply.get("reason", "")).strip()
        proposed = _ids(reply.get("dish_ids"))
        outcome.reason = reason
        outcome.log.append(f"attempt {attempt}: {verdict} {list(proposed)}")

        if verdict == "keep" or not proposed or set(proposed) == set(current):
            outcome.verdict, outcome.proposed_ids = "keep", current
            outcome.accepted = True
            outcome.check = plan_check
            break

        check = check_meal(proposed, items, profile)
        outcome.proposed_ids, outcome.check = proposed, check
        if check.passed:
            outcome.verdict, outcome.accepted = "change", True
            break
        failures = "; ".join(f"{c.name}: {c.detail}" for c in check.failures())
        outcome.log.append(f"code rejected: {failures}")
        outcome.verdict, outcome.accepted = "rejected", False
        messages += [
            {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)},
            {"role": "user", "content": f"The code rejected that meal: {failures}. "
                                        "Fix it and reply with the same JSON format."},
        ]

    outcome.ms = round((perf_counter() - started) * 1000, 1)
    return outcome


def _demo() -> None:
    from .models import DishInfo

    def item(i: int, cn: str, price: float, **facts) -> EnrichedItem:
        return EnrichedItem(id=i, cn=cn, price_value=price,
                            dish=DishInfo(en=cn, category="dish", **facts))

    menu = [
        item(1, "叉烧饭", 20, vegetarian=False),
        item(2, "番茄鸡蛋面", 15, vegetarian=True, allergens=["egg", "wheat"]),
        item(3, "麻辣牛肉面", 18, vegetarian=False, spice_level=3),
        item(4, "清炒时蔬", 12, vegetarian=True),
    ]
    halal = TasteProfile(party_size=2, budget_total=30, spice_tolerance=1,
                         dietary_notes="halal")
    assert note_restrictions("halal") == {"pork"}
    assert note_restrictions("I love beef") == set()
    assert note_restrictions("no pork please") == {"pork"}

    bad = check_meal([1, 3], menu, halal).by_name()
    assert bad == {"valid dishes": True, "budget": False, "restrictions": True,
                   "typed notes": False, "spice": False, "variety": True,
                   "party size": True}, bad
    good = check_meal([2, 4], menu, halal)
    assert good.passed and good.total == 27, good.checks
    assert not check_meal([2, 2], menu, halal).by_name()["valid dishes"]
    assert not check_meal([9], menu, halal).by_name()["valid dishes"]
    egg = TasteProfile(party_size=2, avoid_allergens=("egg",))
    assert not check_meal([2, 4], menu, egg).by_name()["restrictions"]

    class Fake:
        def __init__(self, replies):
            self.replies = list(replies)

        def chat_text(self, messages):
            return self.replies.pop(0)

    plan = MealPlan(slots=())
    from .recommend import PlanSlot
    plan = MealPlan(slots=(PlanSlot(slot="main", item_id=1, cn="叉烧饭"),
                           PlanSlot(slot="main", item_id=3, cn="麻辣牛肉面")))
    # First proposal is over budget, second fits: accepted after one retry.
    fake = Fake(['{"verdict":"change","reason":"halal","dish_ids":[2,3]}',
                 '{"verdict":"change","reason":"halal and mild","dish_ids":[2,4]}'])
    out = review_plan(plan, menu, halal, fake)
    assert out.accepted and out.verdict == "change" and out.proposed_ids == (2, 4), out
    assert out.attempts == 2
    # Two bad proposals: rejected, user keeps the rule plan.
    fake = Fake(['{"verdict":"change","reason":"x","dish_ids":[1]}'] * 2)
    out = review_plan(plan, menu, halal, fake)
    assert not out.accepted and out.verdict == "rejected"
    print("review self-check: ok")


if __name__ == "__main__":
    _demo()
