"""Fact check: test what the model guessed against what the menu actually prints.

The vision model fills ingredients, spice level, vegetarian and allergens for
every dish, mostly from the name alone. Some of that is printed evidence (辣 in
the name means the dish is spicy) and some is the model's general knowledge
(it "knows" 麻婆豆腐 has pork). This module separates the two:

* A claim the name contradicts is corrected, and the correction is recorded.
  A dish called 青椒牛肉饭 cannot be vegetarian, whatever the model said.
* A claim the name supports is marked as checked.
* A claim nothing on the menu supports is listed in `ai_guess`, so the UI can
  say "AI guess - ask the staff" instead of presenting it as fact.

Rules only ever move towards caution: they add allergens, raise spice, and
turn "vegetarian" off. They never remove an allergen or declare a dish safe.

Pure functions, no network. Run `python -m menu_vision.verify` for a self-check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import EnrichedItem, has_dish_facts

# Characters that mean animal protein. Multi-character entries are matched
# before single ones so 鱼香 (a sauce with no fish) can be excluded.
MEAT_MARKERS: tuple[str, ...] = (
    "肉", "牛", "猪", "鸡", "鸭", "鹅", "羊", "鱼", "虾", "蟹", "排骨", "腊肠",
    "肠", "叉烧", "腩", "鸽", "火腿", "肝", "鱿", "蛤", "贝", "蚝", "鲍", "骨汤",
)
# Names that contain a meat character but are not meat. 鱼香 is a sauce;
# 素肉 is mock meat; 牛奶 is milk; 鸡蛋 is an egg (the final evaluation caught
# 凉瓜鸡蛋饭, bitter melon and egg rice, being marked as meat).
NOT_MEAT: tuple[str, ...] = ("鱼香", "素肉", "牛奶", "水牛奶", "牛油果", "鸡蛋", "鸭蛋", "鹅蛋")

# Spicy markers. 椒 alone is deliberately absent: 青椒 is a mild green pepper.
SPICY_MARKERS: tuple[str, ...] = ("辣", "剁椒", "红油", "泡椒", "椒麻", "水煮", "麻辣")

# Allergen implied by a character in the name -> allergen label the app uses.
ALLERGEN_MARKERS: tuple[tuple[str, str], ...] = (
    ("花生", "peanut"),
    ("芝麻", "sesame"),
    ("虾", "shellfish"),
    ("蟹", "shellfish"),
    ("贝", "shellfish"),
    ("蛤", "shellfish"),
    ("蚝", "shellfish"),
    ("蛋", "egg"),
    ("奶", "dairy"),
    ("豆腐", "soy"),
    ("腐竹", "soy"),
    ("豆干", "soy"),
    ("香干", "soy"),
    ("豆浆", "soy"),
    ("面", "wheat"),
    ("饺", "wheat"),
    ("云吞", "wheat"),
    ("馄饨", "wheat"),
    ("抄手", "wheat"),
    ("包子", "wheat"),
)


def _fish(name: str) -> bool:
    """鱼 means fish, except in 鱼香 (a sauce) and 鱿鱼 (squid, a mollusc)."""
    stripped = name.replace("鱼香", "").replace("鱿鱼", "")
    return "鱼" in stripped


def meat_in(name: str) -> str | None:
    """The first meat marker in a dish name, or None."""
    cleaned = name
    for phrase in NOT_MEAT:
        cleaned = cleaned.replace(phrase, "")
    cleaned = cleaned.replace("鱼香", "")
    for marker in MEAT_MARKERS:
        if marker in cleaned:
            return marker
    return None


def spicy_in(name: str) -> str | None:
    for marker in SPICY_MARKERS:
        if marker in name:
            return marker
    return None


def allergens_in(name: str) -> list[tuple[str, str]]:
    """(marker, allergen) pairs the name proves, de-duplicated by allergen."""
    found: dict[str, str] = {}
    for marker, allergen in ALLERGEN_MARKERS:
        if marker in name and allergen not in found:
            found[allergen] = marker
    if _fish(name) and "fish" not in found:
        found["fish"] = "鱼"
    return [(marker, allergen) for allergen, marker in found.items()]


@dataclass
class CheckSummary:
    dishes_checked: int = 0
    corrections: int = 0
    confirmed: int = 0
    guesses: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "dishes_checked": self.dishes_checked,
            "corrections": self.corrections,
            "confirmed": self.confirmed,
            "guesses": self.guesses,
        }


def check_item(item: EnrichedItem) -> tuple[int, int, int]:
    """Check one dish in place. Returns (corrections, confirmed, guesses)."""
    dish = item.dish
    name = item.cn
    checks: list[str] = []
    guesses: list[str] = []
    corrections = confirmed = 0

    # --- vegetarian ------------------------------------------------------
    meat = meat_in(name)
    if meat is not None:
        if dish.vegetarian is not False:
            checks.append(f"Name contains {meat}, so it is not vegetarian (corrected).")
            dish.vegetarian = False
            corrections += 1
        else:
            confirmed += 1
    elif dish.vegetarian is True:
        # No meat in the name is not proof: broth, lard and dried shrimp hide.
        guesses.append("vegetarian")

    # --- spice -------------------------------------------------------------
    spicy = spicy_in(name)
    if spicy is not None:
        if dish.spice_level < 2:
            checks.append(f"Name contains {spicy}, so spice raised to 2/3 (corrected).")
            dish.spice_level = 2
            corrections += 1
        else:
            confirmed += 1
    elif dish.spice_level > 0:
        guesses.append("spice level")

    # --- allergens -----------------------------------------------------------
    listed = {allergen.strip().lower() for allergen in dish.allergens}
    proven = allergens_in(name)
    for marker, allergen in proven:
        if allergen in listed:
            confirmed += 1
        else:
            dish.allergens.append(allergen)
            listed.add(allergen)
            checks.append(f"Name contains {marker}, so {allergen} added (corrected).")
            corrections += 1
    proven_set = {allergen for _, allergen in proven}
    if listed - proven_set:
        guesses.append("some allergens")

    # --- ingredients and category: always inferred unless printed -----------
    if dish.ingredients:
        guesses.append("ingredients")

    dish.checks = checks
    dish.ai_guess = guesses
    return corrections, confirmed, len(guesses)


def check_items(items: Iterable[EnrichedItem]) -> CheckSummary:
    """Fact-check every described dish. Undescribed dishes are left alone."""
    summary = CheckSummary()
    for item in items:
        if not has_dish_facts(item):
            continue
        fixed, ok, guessed = check_item(item)
        summary.dishes_checked += 1
        summary.corrections += fixed
        summary.confirmed += ok
        summary.guesses += guessed
    return summary


def _demo() -> None:
    from .models import DishInfo

    def item(cn: str, **facts) -> EnrichedItem:
        info = DishInfo(en="x", category="dish", **facts)
        return EnrichedItem(id=1, cn=cn, dish=info)

    beef = item("青椒牛肉饭", vegetarian=True)
    check_item(beef)
    assert beef.dish.vegetarian is False and beef.dish.checks

    fish_sauce = item("鱼香茄子", vegetarian=True)
    check_item(fish_sauce)
    assert fish_sauce.dish.vegetarian is True and "vegetarian" in fish_sauce.dish.ai_guess

    green_pepper = item("青椒土豆丝", spice_level=0)
    check_item(green_pepper)
    assert green_pepper.dish.spice_level == 0

    hot = item("麻辣烫", spice_level=0)
    check_item(hot)
    assert hot.dish.spice_level == 2

    peanut = item("花生酱拌面", allergens=["soy"])
    check_item(peanut)
    assert "peanut" in peanut.dish.allergens and "wheat" in peanut.dish.allergens
    assert "soy" in peanut.dish.allergens  # never removed

    milk = item("超浓水牛奶双皮奶", vegetarian=True)
    check_item(milk)
    assert milk.dish.vegetarian is True and "dairy" in milk.dish.allergens

    egg = item("凉瓜鸡蛋饭", vegetarian=True)
    check_item(egg)
    assert egg.dish.vegetarian is True and "egg" in egg.dish.allergens

    squid = item("鱿鱼须", allergens=[])
    check_item(squid)
    assert "fish" not in squid.dish.allergens and squid.dish.vegetarian is not True
    print("verify self-check: ok")


if __name__ == "__main__":
    _demo()
