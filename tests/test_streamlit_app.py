"""Headless tests of the Streamlit page with Streamlit's own AppTest.

These drive the real page: widgets, callbacks, the saved-menu library and the
meal plan. No browser and no network: the API key is blanked, so a sample can
only open from its saved scan in `library_seed/`.

    python -m unittest discover -s tests -t tests -p "test_streamlit_app.py"
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_DIR = Path(__file__).resolve().parent.parent
SEEDED = sorted(p.stem + ".jpg" for p in (PROJECT_DIR / "library_seed").glob("*.json"))

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # streamlit missing or too old for the testing API
    AppTest = None  # type: ignore[assignment]


@unittest.skipUnless(AppTest is not None, "streamlit is not installed")
class PageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        # A blank key means no model call can happen; a fresh data dir means the
        # real profile and library are never touched.
        self.env = mock.patch.dict(
            os.environ, {"MENU_LLM_API_KEY": "", "OPENAI_API_KEY": "",
                         "MENU_DATA_DIR": self.tmp.name},
        )
        self.env.start()
        self.at = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=60)
        self.at.run()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_landing_has_no_exception_and_explains_the_missing_key(self):
        self.assertFalse(self.at.exception)
        text = " ".join(m.value for m in self.at.markdown)
        self.assertIn("needs a free API key", text)
        self.assertEqual([t.label for t in self.at.tabs], ["New menu", "Saved menus", "Samples"])

    def test_every_sample_has_an_open_button(self):
        keys = {button.key for button in self.at.button}
        for name in ("test.jpg", "test6.jpg", "test7.jpg"):
            self.assertIn(f"pick_{name}", keys)

    @unittest.skipUnless(SEEDED, "no seeds generated yet")
    def test_a_saved_sample_opens_without_any_model_call(self):
        self.at.button(key=f"pick_{SEEDED[0]}").click().run()
        self.assertFalse(self.at.exception)
        self.assertEqual([t.label for t in self.at.tabs],
                         ["Your order", "All dishes", "Prices", "How it works"])
        captions = " ".join(c.value for c in self.at.caption)
        markdown = " ".join(m.value for m in self.at.markdown); self.assertIn("Checked by the code", captions + markdown)

    @unittest.skipUnless(SEEDED, "no seeds generated yet")
    def test_table_settings_change_the_plan_heading(self):
        self.at.button(key=f"pick_{SEEDED[0]}").click().run()
        self.at.number_input(key="party_size").set_value(4)
        self.at.button(key="table_apply").click().run()
        subheaders = " ".join(s.value for s in self.at.subheader)
        markdown = " ".join(m.value for m in self.at.markdown); self.assertIn("Your order for 4 people", markdown)

    @unittest.skipUnless(SEEDED, "no seeds generated yet")
    def test_choosing_another_menu_returns_to_the_picker(self):
        self.at.button(key=f"pick_{SEEDED[0]}").click().run()
        self.at.button(key="back").click().run()
        self.assertEqual([t.label for t in self.at.tabs], ["New menu", "Saved menus", "Samples"])

    def test_table_changes_wait_for_apply(self):
        """Typing a new party size must not re-plan until Apply (no panel collapse)."""
        self.at.button(key=f"pick_{SEEDED[0]}").click().run() if SEEDED else None
        before = " ".join(m.value for m in self.at.markdown)
        self.at.number_input(key="party_size").set_value(5)
        self.at.run()
        after = " ".join(m.value for m in self.at.markdown)
        self.assertEqual("Your order for 5 people" in after, False)
        self.assertEqual(before.count("Your order for 5"), after.count("Your order for 5"))

    def test_profile_is_saved_to_the_data_dir(self):
        self.at.number_input(key="party_size").set_value(3)
        self.at.button(key="read_menu").click().run()
        self.assertTrue((Path(self.tmp.name) / "profile.json").exists())


class NewMenuFlowTests(PageTests):
    """Reading starts only from the button, and Saved menus holds only your scans."""

    def test_read_without_a_photo_asks_for_one(self):
        self.at.button(key="read_menu").click().run()
        self.assertFalse(self.at.exception)
        self.assertIn("Add a photo of the menu first.", [w.value for w in self.at.warning])
        self.assertEqual([t.label for t in self.at.tabs], ["New menu", "Saved menus", "Samples"])

    def test_saved_menus_does_not_list_the_samples(self):
        open_buttons = [b.key for b in self.at.button if (b.key or "").startswith("open_")]
        self.assertEqual(open_buttons, [])
        self.assertTrue(any("Menus you read are saved here" in i.value for i in self.at.info))

    def test_a_saved_menu_can_be_deleted(self):
        from menu_vision.library import MenuLibrary
        from menu_vision.models import MenuResult
        lib = MenuLibrary(Path(self.tmp.name))
        lib.save("Da Fu Di", b"photo", MenuResult(items=[]), filename="dafudi.jpg")
        self.at.run()
        self.assertIn("Da Fu Di", self.at.selectbox(key="saved_restaurant").options[0])
        menu_id = lib.menus()[0].id
        self.at.button(key=f"delete_{menu_id}").click().run()
        self.assertFalse(self.at.exception)
        self.assertEqual([m for m in lib.menus() if not m.seeded], [])
        self.assertTrue(any("Menus you read are saved here" in i.value for i in self.at.info))


if __name__ == "__main__":
    unittest.main(verbosity=2)
