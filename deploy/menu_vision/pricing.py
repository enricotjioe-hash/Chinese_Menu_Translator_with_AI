"""Price comparison, computed instead of described.

The model used to write `price_comment` itself. On a 16-item roast-meat board it
called three different dishes "the cheapest rice dish on the menu", and called a
22 CNY bowl "below average" when it sat above the median of its own group. Those
claims are arithmetic, not language: doing them here makes every sentence
checkable, keeps the numbers consistent with `price_value`, and removes ~15
output tokens per dish from the bill.

Nothing in this module touches the network, so it is trivially testable.
"""

from __future__ import annotations

import re
import statistics

from .models import EnrichedItem

NO_PRICE = "No price printed for this item on the menu."

# A string holding nothing but a price.
#
# The leading group is limited to a currency marker or a known transcription
# confusion for one ("苹" for ¥, "羊" for ¥, "Y"/"y" for ¥). A looser "any two
# junk characters" rule looked tempting but silently turned "销量96" (units sold)
# into a price of 96, so the allowed prefixes are explicit.
#
# Cantonese roast-meat boards price by portion ("88例") or per half bird
# ("50元半只"), with no 元 at all, so a bare number followed by a unit word is a
# price. Without this, "88例" is a plausible-looking name and every one of those
# rows ends up as a phantom dish.
_PRICE_UNITS = r"(?:半只|份|例|只|个|串|碗|盘|盒|杯|瓶|罐|笼|碟|斤|两|位|人|条|打|起)"

PRICE_ONLY_RE = re.compile(
    r"^\s*(?:(?:RMB|CNY)\s*)?[¥￥$苹羊Yy]?\s*"
    r"(?P<num>\d{1,4}(?:[.,]\d{1,2})?)"
    r"\s*(?:元|块钱|块|圆)?"
    # A per-unit price may also print how many units it buys: "16元/15个",
    # "16元14个", "8元/笼". Without the optional count these are read as dish
    # names and the whole row loses its price.
    rf"(?:\s*[/／]?\s*(?:\d{{1,3}}\s*)?{_PRICE_UNITS})?"
    r"\s*$",
    re.IGNORECASE,
)


def parse_price(text: str, max_len: int = 8) -> tuple[float, str] | None:
    """Return (value, raw) if `text` is only a price, else None.

    The model transcribes the printed price string; this decides whether that
    string really is a price and what number it means. Keeping the arithmetic
    here means a price can never be invented by the model.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > max_len:
        return None
    match = PRICE_ONLY_RE.match(stripped)
    if not match:
        return None
    value = float(match.group("num").replace(",", "."))
    # Menus do sell 0.5 RMB items, but a bare "0" or absurd value is noise.
    if value <= 0 or value > 9999:
        return None
    return value, stripped


# Menus outside mainland China print their own currency ("RM38" in Malaysia).
# The first version only knew yuan, so a ringgit menu came back with 24 prices
# "kept as text only" and no total. Each code maps to the symbol shown.
CURRENCY_SYMBOLS: dict[str, str] = {
    "CNY": "¥", "MYR": "RM", "SGD": "S$", "HKD": "HK$", "TWD": "NT$", "USD": "US$",
}
_CURRENCY_CODES = {
    "RM": "MYR", "MYR": "MYR", "S$": "SGD", "SGD": "SGD", "HK$": "HKD", "HKD": "HKD",
    "NT$": "TWD", "TWD": "TWD", "US$": "USD", "USD": "USD",
}
# A currency marker followed by an amount, anywhere in the printed string:
# "RM38", "RM38/px", "Half RM120/ Whole RM228" (the first price is taken),
# "S$ 12.50", "RM1,280". RM is not RMB (yuan).
_FOREIGN_PRICE_RE = re.compile(
    r"(?P<cur>RM(?!B)|MYR|S\$|SGD|HK\$|HKD|NT\$|TWD|US\$|USD)\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d{1,5}(?:\.\d{1,2})?)",
    re.IGNORECASE,
)


def currency_symbol(currency: str | None) -> str:
    code = (currency or "CNY").upper()
    return CURRENCY_SYMBOLS.get(code, f"{code} ")


def read_price(text: str) -> tuple[float | None, str | None]:
    """(value, currency) for a printed price string, or (None, None).

    Yuan formats go through `parse_price` (currency "CNY"); a foreign marker
    ("RM38") is read here. The currency is None only when nothing was found.
    """
    stripped = (text or "").strip()
    if not stripped:
        return None, None
    parsed = parse_price(stripped)
    if parsed:
        return parsed[0], "CNY"
    match = _FOREIGN_PRICE_RE.search(stripped)
    if match:
        value = float(match.group("num").replace(",", ""))
        if 0 < value < 100000:
            return value, _CURRENCY_CODES[match.group("cur").upper()]
    return None, None


def menu_currency(items) -> str:
    """The currency most of a menu's prices are in (CNY when nothing is priced)."""
    counts: dict[str, int] = {}
    for item in items:
        if item.price_value is not None:
            code = (item.currency or "CNY").upper()
            counts[code] = counts.get(code, 0) + 1
    return max(counts, key=counts.get) if counts else "CNY"


def format_price(value: float | None, currency: str = "CNY") -> str:
    """Human-facing price label: `¥18.5`, `¥7.65`, `RM38`, `S$12.5`."""
    if value is None:
        return ""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{currency_symbol(currency)}{text}"


def _money(value: float, currency: str = "CNY") -> str:
    return f"{value:g} {(currency or 'CNY').upper()}"


def _plural(word: str, count: int) -> str:
    if count == 1:
        return word
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    return word + "s"


def _group_label(category: str, count: int, same_category: bool) -> str:
    if same_category and category:
        return f"the {count} {_plural(category, count)} here"
    return f"the {count} priced dishes here"


def unit_of(price_raw: str | None) -> str:
    """How the printed price is measured.

    Cantonese roast shops sell the same bird by portion ("88例") or by half bird
    ("50元半只"), and those numbers are not comparable. Detect it from the raw
    text rather than translating it: "half bird" is a safe literal rendering of
    the printed unit.

    Public because the recommender groups peers by it too, and two modules
    disagreeing about what counts as a comparable price is exactly the bug this
    whole file exists to prevent.
    """
    raw = price_raw or ""
    if "半只" in raw:
        return "half bird"
    if "只" in raw:
        return "whole bird"
    return "portion"


# Kept as an alias so the existing call sites and tests read unchanged.
_unit = unit_of


def _comment(item: EnrichedItem, priced: list[EnrichedItem]) -> str:
    value = item.price_value
    cur = item.currency or "CNY"
    if value is None:
        return NO_PRICE

    unit = _unit(item.price_raw)
    category = (item.dish.category or "").strip().lower()
    same_unit = [other for other in priced if _unit(other.price_raw) == unit]
    peers = [
        other
        for other in same_unit
        if category and (other.dish.category or "").strip().lower() == category
    ]
    # Comparing a 16 CNY rice bowl with a 68 CNY plate of ribs says nothing
    # useful, so prefer the same category - but only if there are enough of them
    # for a median to mean anything.
    same_category = len(peers) >= 3
    if not same_category:
        peers = same_unit

    values = [peer.price_value for peer in peers]
    if len(values) < 3:
        if len(values) <= 1:
            if unit != "portion":
                return f"{_money(value, cur)} - the only item priced per {unit} here."
            return f"{_money(value, cur)} - the only priced item on this menu."
        return f"{_money(value, cur)} - too few prices on this menu to compare."

    median = statistics.median(values)
    group = _group_label(category, len(values), same_category)
    low, high = min(values), max(values)

    if value == low:
        tied = sum(1 for other in values if other == low)
        head = "the cheapest" if tied == 1 else f"tied for cheapest ({tied} at this price)"
        return f"{_money(value, cur)} - {head} of {group} (median {_money(median, cur)})."
    if value == high:
        tied = sum(1 for other in values if other == high)
        head = (
            "the most expensive"
            if tied == 1
            else f"tied for most expensive ({tied} at this price)"
        )
        return f"{_money(value, cur)} - {head} of {group} (median {_money(median, cur)})."

    difference = value - median
    # Within a yuan of the median is "typical": spelling out "0.5 CNY above the
    # median" is technically true and useless to a customer.
    if abs(difference) <= 1.0:
        return f"{_money(value, cur)} - about the typical price of {group} (median {_money(median, cur)})."
    side = "below" if difference < 0 else "above"
    return (
        f"{_money(value, cur)} - {abs(difference):g} {cur} {side} the median of {group} "
        f"({_money(median, cur)})."
    )


def annotate_prices(items: list[EnrichedItem]) -> None:
    """Fill `dish.price_comment` for every item, priced or not.

    Runs after enrichment, so it can group by the model's `category`. It also
    overwrites whatever the model said about price, which is the point.
    """
    priced = [item for item in items if item.price_value is not None]
    for item in items:
        item.dish.price_comment = _comment(item, priced)


_PIECES_RE = re.compile(r"(\d{1,3})\s*(个|只|串|块|片|根)")


def portion_label(price_raw: str | None) -> str:
    """What the printed price buys, in English: "5 pcs", "per basket", "half bird".

    Empty for an ordinary portion (份 or nothing), so the UI only shows a label
    when the unit changes what the number means. Interim test6 showed "8元/5个"
    as just "¥8"; the five meatballs were lost.
    """
    raw = (price_raw or "").replace(" ", "")
    if not raw:
        return ""
    low = raw.lower()
    # English units on menus outside mainland China ("RM38/px", "RM88/pc").
    if "half" in low and "whole" in low:
        return "half / whole"
    if re.search(r"/(?:px|pax|person|pp)\b", low):
        return "per person"
    if re.search(r"/(?:pc|pcs|piece)\b", low):
        return "per piece"
    if "半只" in raw:
        return "half bird"
    match = _PIECES_RE.search(raw.split("元", 1)[-1] if "元" in raw else raw)
    if match:
        count = int(match.group(1))
        if match.group(2) == "只":
            return f"{count} whole" if count > 1 else "whole bird"
        return f"{count} pcs" if count != 1 else "1 pc"
    for marker, label in (("只", "whole bird"), ("笼", "per basket"), ("碗", "per bowl"),
                          ("斤", "per jin (500 g)"), ("两", "per liang (50 g)"),
                          ("例", "per plate"), ("杯", "per cup"), ("串", "per skewer")):
        if marker in raw:
            return label
    return ""


if __name__ == "__main__":
    for raw, want in [("8元/5个", "5 pcs"), ("16元14个", "14 pcs"), ("12元/15个", "15 pcs"),
                      ("8元/笼", "per basket"), ("50元半只", "half bird"), ("88例", "per plate"),
                      ("12元/份", ""), ("15元", ""), (None, ""),
                      ("RM38/px", "per person"), ("RM88/pc", "per piece"),
                      ("Half RM120/ Whole RM228", "half / whole"), ("RM38", "")]:
        assert portion_label(raw) == want, (raw, portion_label(raw), want)
    print("portion self-check: ok")
