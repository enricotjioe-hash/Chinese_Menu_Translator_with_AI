"""Tests for the final-version features. No network: every model call is faked.

    python -m unittest discover -s tests -t tests -p "test_final_features.py"

Covers the interim fixes and the three changes from the interim feedback:
the fact check (verify.py), the saved-menu library (library.py), the AI meal
review with the code re-check (review.py), menu notes, portion labels, filled
staff phrases, and the OCR -> Vision switch on failure.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from menu_vision.advisor import ask_about_dish, staff_phrase  # noqa: E402
from menu_vision.config import Settings  # noqa: E402
from menu_vision.library import MenuLibrary, SAMPLE_RESTAURANTS  # noqa: E402
from menu_vision.llm import LLMError  # noqa: E402
from menu_vision.models import DishInfo, EnrichedItem, MenuResult, OcrBox  # noqa: E402
from menu_vision.pipeline import scan_menu  # noqa: E402
from menu_vision.preferences import TasteProfile  # noqa: E402
from menu_vision.pricing import portion_label  # noqa: E402
from menu_vision.recommend import MealPlan, PlanSlot, build_plan  # noqa: E402
from menu_vision.review import check_meal, note_restrictions, review_plan  # noqa: E402
from menu_vision.verify import check_item, check_items  # noqa: E402
from menu_vision.vision import split_notes  # noqa: E402


def dish(i: int, cn: str, price: float | None = 10, **facts) -> EnrichedItem:
    facts.setdefault("en", cn)
    facts.setdefault("category", "dish")
    return EnrichedItem(id=i, cn=cn, price_value=price, dish=DishInfo(**facts))


def jpeg(size=(400, 120)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="JPEG")
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
class FactCheckTests(unittest.TestCase):
    def test_meat_in_name_overrules_vegetarian(self):
        item = dish(1, "青椒牛肉饭", vegetarian=True)
        fixed, _, _ = check_item(item)
        self.assertEqual(fixed, 1)
        self.assertIs(item.dish.vegetarian, False)
        self.assertIn("not vegetarian", item.dish.checks[0])

    def test_fish_fragrant_sauce_is_not_fish(self):
        item = dish(1, "鱼香茄子", vegetarian=True)
        check_item(item)
        self.assertIs(item.dish.vegetarian, True)
        self.assertNotIn("fish", item.dish.allergens)
        self.assertIn("vegetarian", item.dish.ai_guess)

    def test_green_pepper_is_not_spicy_but_la_is(self):
        mild, hot = dish(1, "青椒土豆丝", spice_level=0), dish(2, "麻辣香锅", spice_level=0)
        check_items([mild, hot])
        self.assertEqual(mild.dish.spice_level, 0)
        self.assertEqual(hot.dish.spice_level, 2)

    def test_allergens_are_only_ever_added(self):
        item = dish(1, "花生酱拌面", allergens=["sesame"])
        check_item(item)
        self.assertEqual(set(item.dish.allergens), {"sesame", "peanut", "wheat"})

    def test_undescribed_dishes_are_left_alone(self):
        item = EnrichedItem(id=1, cn="牛肉面")  # no facts at all
        summary = check_items([item])
        self.assertEqual(summary.dishes_checked, 0)
        self.assertIsNone(item.dish.vegetarian)


# --------------------------------------------------------------------------- #
class NotesAndPortionTests(unittest.TestCase):
    def test_note_objects_are_split_from_dishes(self):
        rows = [
            {"cn": "肥牛卷", "price": "9元"},
            {"note_cn": "牛肉不支持单点", "note_en": "Beef cannot be ordered alone"},
            {"note_cn": "牛肉不支持单点", "note_en": "Beef cannot be ordered alone"},
        ]
        notes, dishes = split_notes(rows)
        self.assertEqual(notes, [{"cn": "牛肉不支持单点", "en": "Beef cannot be ordered alone"}])
        self.assertEqual(dishes, [rows[0]])

    def test_notes_reach_the_result(self):
        class Vision:
            model = "fake"
            last_usage = {}

            def chat_json_messages(self, messages):
                return [
                    {"cn": "肥牛卷", "price": "9元", "en": "Beef rolls", "category": "meat",
                     "vegetarian": False},
                    {"note_cn": "牛肉不支持单点", "note_en": "Beef cannot be ordered alone"},
                ]

        result = scan_menu(jpeg(), settings=Settings(llm_api_key="k"), client=Vision())
        self.assertEqual(len(result.items), 1)
        self.assertEqual(result.notes[0]["cn"], "牛肉不支持单点")
        self.assertEqual(result.dropped, [])
        self.assertIn("fact_check", result.metrics)

    def test_portion_labels(self):
        cases = {"8元/5个": "5 pcs", "16元14个": "14 pcs", "8元/笼": "per basket",
                 "50元半只": "half bird", "12元/份": "", "15元": ""}
        for raw, want in cases.items():
            self.assertEqual(portion_label(raw), want, raw)


# --------------------------------------------------------------------------- #
class StaffPhraseTests(unittest.TestCase):
    def test_phrase_never_contains_a_blank(self):
        item = dish(1, "麻婆豆腐", en="Mapo Tofu")
        cn, en = staff_phrase(item, "peanut")
        self.assertIn("麻婆豆腐", cn)
        self.assertIn("花生", cn)
        self.assertNotIn("…", cn)
        self.assertIn("peanut", en)

    def test_allergen_answer_fills_the_phrase_from_the_question(self):
        item = dish(1, "麻婆豆腐", en="Mapo Tofu", allergens=[])
        answer = ask_about_dish(item, "Does it have sesame?", TasteProfile())
        self.assertIn("芝麻", answer.text)
        self.assertNotIn("…", answer.text)


# --------------------------------------------------------------------------- #
class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = MenuLibrary(Path(self.tmp.name))

    def tearDown(self):
        self.lib._conn.close()
        self.tmp.cleanup()

    def test_same_photo_is_found_without_rescanning(self):
        result = MenuResult(items=[dish(1, "酸辣土豆丝")])
        self.lib.save("Canteen 2", b"photo", result, filename="a.jpg")
        found = self.lib.find_photo(b"photo")
        self.assertIsNotNone(found)
        self.assertEqual(found[1].items[0].cn, "酸辣土豆丝")
        self.assertEqual(self.lib.image(found[0].id), b"photo")

    def test_menus_are_grouped_by_restaurant(self):
        result = MenuResult(items=[dish(1, "a")])
        self.lib.save("Noodle stall", b"1", result)
        self.lib.save("Noodle stall", b"2", result)
        self.lib.save("  Canteen   2 ", b"3", result)
        self.assertEqual(self.lib.restaurants(), [("Canteen 2", 1), ("Noodle stall", 2)])

    def test_bundled_seeds_load_once(self):
        seed_dir = ROOT / "library_seed"
        if not any(seed_dir.glob("*.json")):
            self.skipTest("no seeds generated yet")
        first = self.lib.load_seeds(seed_dir, photo_dir=ROOT)
        again = self.lib.load_seeds(seed_dir, photo_dir=ROOT)
        self.assertGreater(first, 0)
        self.assertEqual(again, 0)
        names = {name for name, _ in self.lib.restaurants()}
        self.assertTrue(names <= set(SAMPLE_RESTAURANTS.values()))


# --------------------------------------------------------------------------- #
MENU = [
    dish(1, "叉烧饭", 20, vegetarian=False),
    dish(2, "番茄鸡蛋面", 15, vegetarian=True, allergens=["egg", "wheat"]),
    dish(3, "麻辣牛肉面", 18, vegetarian=False, spice_level=3),
    dish(4, "清炒时蔬", 12, vegetarian=True),
]
PLAN = MealPlan(slots=(PlanSlot(slot="main", item_id=1, cn="叉烧饭"),
                       PlanSlot(slot="main", item_id=3, cn="麻辣牛肉面")))


class FakeText:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat_text(self, messages):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class MealCheckTests(unittest.TestCase):
    def test_typed_notes_are_read_narrowly(self):
        self.assertEqual(note_restrictions("halal"), {"pork"})
        self.assertEqual(note_restrictions("no pork please"), {"pork"})
        self.assertEqual(note_restrictions("I love beef"), set())
        self.assertEqual(note_restrictions("I don't eat beef or fish"), {"beef"})

    def test_every_rule_can_fail(self):
        halal = TasteProfile(party_size=2, budget_total=30, spice_tolerance=1,
                             dietary_notes="halal")
        checks = check_meal([1, 3], MENU, halal).by_name()
        self.assertFalse(checks["budget"])
        self.assertFalse(checks["typed notes"])
        self.assertFalse(checks["spice"])
        self.assertTrue(check_meal([2, 4], MENU, halal).passed)
        self.assertFalse(check_meal([2, 2], MENU, halal).by_name()["valid dishes"])
        self.assertFalse(check_meal([2], MENU, TasteProfile(party_size=6)).by_name()["party size"])
        egg = TasteProfile(party_size=2, avoid_allergens=("egg",))
        self.assertFalse(check_meal([2, 4], MENU, egg).by_name()["restrictions"])


class ReviewTests(unittest.TestCase):
    halal = TasteProfile(party_size=2, budget_total=30, spice_tolerance=1, dietary_notes="halal")

    def test_bad_proposal_is_sent_back_then_accepted(self):
        fake = FakeText(['{"verdict":"change","reason":"r","dish_ids":[2,3]}',
                         '{"verdict":"change","reason":"r","dish_ids":[2,4]}'])
        out = review_plan(PLAN, MENU, self.halal, fake)
        self.assertTrue(out.accepted)
        self.assertEqual(out.proposed_ids, (2, 4))
        self.assertEqual(fake.calls, 2)

    def test_two_bad_proposals_keep_the_rule_plan(self):
        fake = FakeText(['{"verdict":"change","reason":"r","dish_ids":[1]}'] * 2)
        out = review_plan(PLAN, MENU, self.halal, fake)
        self.assertFalse(out.accepted)
        self.assertEqual(out.verdict, "rejected")

    def test_invented_dish_is_rejected(self):
        fake = FakeText(['{"verdict":"change","reason":"r","dish_ids":[2,99]}'] * 2)
        out = review_plan(PLAN, MENU, self.halal, fake)
        self.assertFalse(out.accepted)

    def test_network_failure_keeps_the_rule_plan(self):
        out = review_plan(PLAN, MENU, self.halal, FakeText([LLMError("down")]))
        self.assertEqual(out.verdict, "error")
        self.assertFalse(out.accepted)

    def test_no_key_means_no_review(self):
        self.assertEqual(review_plan(PLAN, MENU, self.halal, None).verdict, "error")


# --------------------------------------------------------------------------- #
class FeedbackLoopTests(unittest.TestCase):
    """Tapping 'Not again' must change the next plan (interim: feedback untested)."""

    def test_disliked_dish_leaves_the_plan(self):
        from menu_vision.preferences import event_from_item

        menu = [dish(i, name, 10, category="noodle", vegetarian=False)
                for i, name in enumerate(["牛肉面", "鸡肉面", "猪肉面"], start=1)]
        profile = TasteProfile(party_size=1)
        first = build_plan(menu, profile).plan.slots[0].item_id
        events = [event_from_item(next(m for m in menu if m.id == first), "dislike")]
        second = build_plan(menu, profile, events).plan.slots[0].item_id
        self.assertNotEqual(first, second)


# --------------------------------------------------------------------------- #
class OcrFallbackTests(unittest.TestCase):
    """Interim P0: OCR waited up to 12 minutes then failed. Now it switches."""

    class Engine:
        name = "fake-ocr"

        def read(self, image_bgr):
            return [OcrBox(text="酸辣土豆丝", confidence=0.95, x0=40, y0=40, x1=300, y1=90),
                    OcrBox(text="11元", confidence=0.92, x0=330, y0=42, x1=400, y1=88)]

    class DeadText:
        model = "glm-dead"
        last_usage = {}

        def chat_json(self, system, user):
            raise LLMError("Remote end closed connection without response")

    class Vision:
        model = "glm-vision"
        last_usage = {}

        def chat_json_messages(self, messages):
            return [{"cn": "酸辣土豆丝", "price": "11元", "en": "Hot and Sour Potato",
                     "category": "vegetable", "vegetarian": True}]

    def test_failed_ocr_switches_to_vision(self):
        with mock.patch("menu_vision.pipeline.default_client", return_value=self.DeadText()), \
             mock.patch("menu_vision.pipeline.vision_client", return_value=self.Vision()):
            result = scan_menu(jpeg(), settings=Settings(llm_api_key="k"),
                               engine=self.Engine(), extractor="ocr")
        self.assertEqual(result.extractor, "vision")
        self.assertEqual(result.metrics.get("fell_back_from"), "ocr")
        self.assertEqual(result.items[0].dish.en, "Hot and Sour Potato")
        self.assertIn("re-read with the Vision model", result.warnings[0])

    def test_missing_ocr_engine_is_a_message_not_a_crash(self):
        with mock.patch("menu_vision.pipeline.extract_boxes",
                        side_effect=ModuleNotFoundError("easyocr")):
            result = scan_menu(jpeg(), settings=Settings(llm_api_key=""), extractor="vision")
        self.assertEqual(result.items, [])
        self.assertTrue(any("API key" in w for w in result.warnings))


if __name__ == "__main__":
    unittest.main(verbosity=2)
