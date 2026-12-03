"""Menu Vision: photograph a Chinese menu, understand it, and order well.

Run it with:

    python -m streamlit run streamlit_app.py

Page structure, top to bottom (one column, so it works on a phone at the
counter, where the old sidebar settings were hidden behind a menu button):

    1  Your menu    take a photo / upload / saved menus / samples
    2  Your table   party, budget, spice, restrictions (collapsed summary)
    result          meal plan · all dishes · price table · how it was read

The sidebar keeps only the advanced options (translation toggle, model details)
and the taste memory. One multimodal call reads every photo; the OCR reader was
removed after the interim evaluation (80% of dishes found vs 100% for Vision).

The page is deliberately thin: reading, checking, planning and reviewing all
live in `menu_vision`, so the CLI, the tests and the evaluation harness run the
exact same code as the app.
"""

from __future__ import annotations

import dataclasses
import hashlib
import html
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from menu_vision.advisor import (  # noqa: E402
    Answer,
    allergen_in_question,
    ask_about_dish,
    ask_about_menu,
    staff_phrase,
    text_client,
)
from menu_vision.config import Settings  # noqa: E402
from menu_vision.library import SAMPLE_RESTAURANTS, MenuLibrary, clean_name  # noqa: E402
from menu_vision.llm import OpenAICompatibleClient  # noqa: E402
from menu_vision.models import EnrichedItem, MenuResult, has_dish_facts  # noqa: E402
from menu_vision.pipeline import scan_menu  # noqa: E402
from menu_vision.preferences import (  # noqa: E402
    TasteProfile,
    append_event,
    clear_history,
    derive_profile,
    event_from_item,
    load_events,
    load_profile,
    save_profile,
    venue_key,
)
from menu_vision.pricing import portion_label  # noqa: E402
from menu_vision.recommend import (  # noqa: E402
    Recommendation,
    ScoredDish,
    build_plan,
)
from menu_vision.report import (  # noqa: E402
    items_dataframe,
    rejected_dataframe,
    summary,
    thumbnail,
    to_csv_bytes,
)
from menu_vision.review import MealCheck, ReviewOutcome, check_meal, review_plan  # noqa: E402

# What makes each bundled sample photo hard to read (shown on the gallery card).
SAMPLES: dict[str, str] = {
    "test7.jpg": "Blurry photo, bilingual",
    "test4.jpg": "Left column cut off",
    "test.jpg": "Clean printed menu",
    "test2.jpg": "No prices printed",
    "test5.jpg": "Prices with units",
    "test6.jpg": "Two columns, a menu rule",
    "test3.jpg": "Delivery-app screenshot",
    "test8.jpg": "Sticker over a dish",
}

SPICE_LABELS = {0: "None", 1: "A little", 2: "Medium", 3: "Very spicy"}
# `spice_level == 0` is the model's default, not a claim of mildness, so the chip
# is only drawn when the dish was actually described (see has_dish_facts).
SPICE_CHIPS = {0: "Not spicy", 1: "Mild", 2: "Medium spicy", 3: "Very spicy"}
SPICE_COLOURS = {0: "gray", 1: "green", 2: "orange", 3: "red"}
COMMON_ALLERGENS = [
    "peanut", "tree nut", "sesame", "soy", "wheat", "gluten", "egg", "milk",
    "dairy", "fish", "shellfish", "msg",
]
CHECK_LABELS = {
    "valid dishes": "Dishes on menu",
    "budget": "Budget",
    "restrictions": "Allergens / vegetarian",
    "typed notes": "Your notes",
    "spice": "Spice",
    "variety": "Variety",
    "party size": "Enough food",
}


def _page_setup() -> None:
    """Page config plus the few layout rules that have no theme token."""
    st.set_page_config(
        page_title="Menu Vision",
        page_icon=":material/restaurant_menu:",
        layout="wide",
    )
    # padding-top is larger than Streamlit's toolbar: at 2.2rem the scan status
    # box slid under the toolbar and its first line was hidden (interim P1).
    st.html(
        """
        <style>
          .block-container, [data-testid="stMainBlockContainer"] {
            padding-top: 4rem !important; padding-bottom: 3rem !important;
            max-width: 1100px !important;
          }
          .staff-card {
            border: 2px solid #18806A; border-radius: 12px;
            padding: 0.9rem 1rem; text-align: center; margin: 0.25rem 0 0.5rem;
          }
          .staff-card .big { font-size: 2.1rem; font-weight: 700; line-height: 1.25; }
          .staff-card .ask { font-size: 1.25rem; margin-top: 0.4rem; }
          .staff-card .en { font-size: 0.85rem; opacity: 0.75; margin-top: 0.3rem; }
          .staff-card ol { text-align: left; font-size: 1.5rem; font-weight: 700;
            line-height: 1.5; margin: 0.4rem 0 0.4rem 1.6rem; padding: 0; }
          /* Streamlit's caption grey measured 4.1:1 on the paper colour (axe);
             inheriting the text colour at 80% clears 4.5:1 in both themes. */
          [data-testid="stCaptionContainer"] { color: inherit !important; opacity: 0.8; }
          /* Same for the yellow warning text (4.07:1); the yellow box still signals it. */
          [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
          [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) * {
            color: inherit !important; }
          /* The active tab keeps a jade underline but its text uses the ink colour:
             dark-mode jade cannot pass 4.5:1 both as button fill and as text. */
          [role="tab"][aria-selected="true"],
          [role="tab"][aria-selected="true"] p { color: inherit !important; }
          [role="tab"][aria-selected="true"] p { font-weight: 650; }
          /* Brand: a small jade 菜 seal and the name. Quiet; the slip is the loud part. */
          .mv-brand { display: flex; align-items: center; gap: 0.6rem; margin: 0; }
          .mv-brand .seal { display: inline-grid; place-items: center; flex: none;
            width: 2.1rem; height: 2.1rem; border-radius: 9px; background: #0B6B57;
            color: #FFFFFF; font-weight: 700; font-size: 1.2rem; }
          .mv-brand .name { font-weight: 750; font-size: 1.25rem; letter-spacing: -0.01em; }
          .mv-brand.big .seal { width: 2.8rem; height: 2.8rem; font-size: 1.6rem; border-radius: 12px; }
          .mv-brand.big .name { font-size: 2rem; }
          /* The order slip: the one bold element. Total on top, a tear line, the dishes. */
          .slip { border: 1px solid rgba(24, 128, 106, 0.35); border-radius: 14px;
            background: rgba(128, 128, 128, 0.06); padding: 0 1rem 0.15rem; margin: 0.2rem 0 0.6rem; }
          .slip-head { display: flex; flex-wrap: wrap; align-items: baseline;
            justify-content: space-between; gap: 0.2rem 1rem; padding: 0.9rem 0 0.75rem;
            border-bottom: 2px dashed rgba(24, 128, 106, 0.45); }
          .slip-head .total { font-size: 2.1rem; font-weight: 750; line-height: 1.05;
            letter-spacing: -0.01em; }
          .slip-head .meta { opacity: 0.85; }
          .slip .order-list li:last-child { border-bottom: none; }
          .order-sum { display: flex; flex-wrap: wrap; align-items: baseline;
            gap: 0.2rem 0.9rem; padding: 0.85rem 1rem; border-radius: 12px;
            background: rgba(128, 128, 128, 0.08); margin: 0.2rem 0 0.4rem; }
          .order-sum .total { font-size: 1.9rem; font-weight: 700; line-height: 1.1; }
          .order-sum .meta { opacity: 0.8; }
          .order-list { list-style: none; margin: 0.1rem 0 0.6rem !important;
            padding: 0 !important; }
          .order-list li { margin: 0 !important; }
          .order-list li { display: flex; justify-content: space-between; gap: 1rem;
            padding: 0.75rem 0.1rem; border-bottom: 1px solid rgba(128, 128, 128, 0.25); }
          .order-list .cn { font-weight: 700; font-size: 1.15rem; letter-spacing: 0.01em; }
          .order-list .en { font-size: 0.88rem; opacity: 0.8; }
          .order-list .why { font-size: 0.8rem; opacity: 0.72; margin-top: 0.1rem; }
          .order-list .price { font-weight: 700; white-space: nowrap; text-align: right; }
          .order-list .unit { display: block; font-weight: 400; font-size: 0.8rem; opacity: 0.75; }
          @media (max-width: 640px) {
            .block-container, [data-testid="stMainBlockContainer"] {
              padding-left: 0.8rem !important; padding-right: 0.8rem !important;
            }
          }
        </style>
        """
    )


_page_setup()


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _mat() -> tuple[int, int, int]:
    """Mat colour behind a thumbnail: one step off the page in either theme."""
    return (31, 31, 31) if st.context.theme.get("type") == "dark" else (242, 246, 244)


def _fit(size: tuple[int, int], max_width: int, max_height: int) -> tuple[int, int]:
    width, height = size
    if width <= 0 or height <= 0:
        return (max_width, max_height)
    scale = min(max_width / width, max_height / height)
    return (max(1, round(width * scale)), max(1, round(height * scale)))


def _display_size(image_bytes: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            return ImageOps.exif_transpose(opened).size
    except Exception:
        return (0, 0)


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _cap(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] if text else text


def _when(stamp: str) -> str:
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return stamp


def _settings() -> Settings:
    return Settings.from_env()


def _data_dir() -> Path:
    return _settings().data_dir


@st.cache_resource
def _library(data_dir: str) -> MenuLibrary:
    """One library per process. Seed scans of the samples are imported once."""
    library = MenuLibrary(Path(data_dir))
    library.load_seeds(photo_dir=PROJECT_DIR)
    return library


def library() -> MenuLibrary:
    return _library(str(_data_dir()))


def _review_client(settings: Settings) -> OpenAICompatibleClient | None:
    if not settings.llm_api_key:
        return None
    return OpenAICompatibleClient(dataclasses.replace(settings, llm_json_mode=False))


# --------------------------------------------------------------------------- #
# Taste memory
# --------------------------------------------------------------------------- #
def _stated_profile() -> tuple[TasteProfile, list[str]]:
    if "stated" not in st.session_state:
        stored, warnings = load_profile(_data_dir())
        st.session_state["stated"] = stored
        st.session_state.setdefault("data_warnings", []).extend(warnings)
    return st.session_state["stated"], st.session_state.get("data_warnings", [])


def _events() -> list:
    if "events" not in st.session_state:
        events, warnings = load_events(_data_dir())
        st.session_state["events"] = events
        st.session_state.setdefault("data_warnings", []).extend(warnings)
    return st.session_state["events"]


def _menu_key() -> str:
    return (st.session_state.get("scan") or {}).get("key", "")


def _record_feedback(item: EnrichedItem, kind: str, venue: str, source: str) -> None:
    """Log a like or dislike (widget callback: runs before the page body)."""
    known = {event.name_key for event in _events()}
    event = event_from_item(item, kind, venue=venue, menu_source=source, known=known)
    warning = append_event(event, _data_dir())
    _events().append(event)
    st.session_state["last_feedback"] = (
        f"Saved: you {'liked' if kind == 'like' else 'did not like'} {item.cn}. "
        "Your next plans take this into account."
    )
    if warning:
        st.session_state.setdefault("data_warnings", []).append(warning)


# --------------------------------------------------------------------------- #
# Choosing a menu (all of these run as widget callbacks)
# --------------------------------------------------------------------------- #
def _set_current(image_bytes: bytes | None, name: str, source: str,
                 menu_id: int | None = None, restaurant: str = "") -> None:
    st.session_state["current"] = {
        "bytes": image_bytes, "name": name, "source": source,
        "menu_id": menu_id, "restaurant": restaurant,
    }
    st.session_state.pop("scan", None)
    st.session_state.pop("force_rescan", None)


def _on_read_new() -> None:
    """The New menu form's submit: photo + where + who's eating, then read.

    Reading used to start the moment a photo was uploaded, before the diner had
    named the restaurant or set the table. Now nothing happens until they press
    "Read this menu", and the scan is saved under the name they typed.
    """
    camera = st.session_state.get("camera_photo") if st.session_state.get("live_camera") else None
    photo = camera or st.session_state.get("upload_photo")
    if photo is None or not getattr(photo, "size", 1):
        st.session_state["new_menu_error"] = "Add a photo of the menu first."
        return
    name = " ".join(str(st.session_state.get("venue_label", "")).split())
    _set_current(photo.getvalue(), getattr(photo, "name", "") or "camera photo",
                 "camera" if camera else "upload", restaurant=name)


def _pick_sample(name: str) -> None:
    path = PROJECT_DIR / name
    if path.exists():
        _set_current(path.read_bytes(), name, "sample",
                     restaurant=SAMPLE_RESTAURANTS.get(name, ""))


def _open_saved(menu_id: int) -> None:
    _set_current(None, "", "saved", menu_id=menu_id)


def _close_menu() -> None:
    st.session_state.pop("current", None)
    st.session_state.pop("scan", None)


def _rescan() -> None:
    st.session_state["force_rescan"] = True
    st.session_state.pop("scan", None)


# --------------------------------------------------------------------------- #
# Page sections
# --------------------------------------------------------------------------- #
def _brand(compact: bool = False) -> None:
    if compact:
        # Once a menu is open the page is about that menu: Back on the left, the
        # name as a quiet anchor, no tagline.
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.button("Back", icon=":material/arrow_back:", key="back",
                      on_click=_close_menu, type="tertiary",
                      help="Back to your menus and samples")
            st.html('<div class="mv-brand"><span class="seal" aria-hidden="true">菜</span>'
                    '<span class="name">Menu Vision</span></div>', width="content")
        return
    st.html('<h1 class="mv-brand big"><span class="seal" aria-hidden="true">菜</span>'
            '<span class="name">Menu Vision</span></h1>')
    st.markdown(
        "Point your phone at a Chinese menu. See what every dish is, what to order "
        "for your table, and how to ask for it."
    )


def _setup_notice() -> None:
    """Replaces the old ModuleNotFoundError crash when no key is configured."""
    with st.container(border=True):
        st.markdown("**One-time setup: this app needs a free API key to read new photos.**")
        st.markdown(
            "1. Create a free account at [bigmodel.cn](https://bigmodel.cn/console/overview) "
            "(new accounts get free tokens).\n"
            "2. Copy your API key.\n"
            "3. Running locally: put `MENU_LLM_API_KEY=your_key` in the `.env` file and "
            "restart. On Streamlit Cloud: add `MENU_LLM_API_KEY` under *Settings → Secrets*."
        )
        st.caption("Until then you can still open the saved menus and the samples below.")


def _saved_menus_panel() -> None:
    """Menus this diner has read. The bundled samples live in their own tab."""
    lib = library()
    own = [menu for menu in lib.menus() if not menu.seeded]
    if not own:
        st.info(
            "Menus you read are saved here under the restaurant's name, so next time "
            "they open instantly. Read one from the **New menu** tab, or try a sample.",
            icon=":material/bookmark:",
        )
        return
    counts: dict[str, int] = {}
    for menu in own:
        counts[menu.restaurant] = counts.get(menu.restaurant, 0) + 1
    names = sorted(counts, key=str.lower)
    choice = st.selectbox(
        "Restaurant", names, key="saved_restaurant",
        format_func=lambda name: f"{name} ({_plural(counts[name], 'menu')})",
    )
    for menu in [m for m in own if m.restaurant == choice]:
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(
                f"**{_plural(menu.dishes, 'dish', 'dishes')}** · {menu.filename or 'photo'}  \n"
                f":gray[saved {_when(menu.scanned_at)}]",
                width="stretch",
            )
            st.button("Open", key=f"open_{menu.id}", icon=":material/menu_book:",
                      on_click=_open_saved, args=(menu.id,))
            # A popover is the confirm step: one tap opens it, a second deletes.
            with st.popover("", icon=":material/delete:", help="Delete this saved menu"):
                st.markdown(f"Delete **{menu.restaurant}**? This cannot be undone.")
                st.button("Delete", key=f"delete_{menu.id}", type="primary",
                          icon=":material/delete:", on_click=_delete_saved, args=(menu.id,))


def _delete_saved(menu_id: int) -> None:
    library().delete(menu_id)


def _sample_gallery() -> None:
    st.caption("Eight real menus, each hard in a different way. They open instantly.")
    names = [name for name in SAMPLES if (PROJECT_DIR / name).exists()]
    for start in range(0, len(names), 4):
        columns = st.columns(4, gap="small")
        for column, name in zip(columns, names[start:start + 4]):
            with column:
                with st.container(border=True, height="stretch", gap="xsmall"):
                    st.image(thumbnail(PROJECT_DIR / name, background=_mat()),
                             width="stretch", alt=f"Sample menu photo: {name}")
                    st.caption(f"**{name}** · {SAMPLES[name]}")
                    st.space("stretch")
                    st.button("Open", key=f"pick_{name}", icon=":material/photo_camera:",
                              width="stretch", on_click=_pick_sample, args=(name,))


def _menu_input(has_key: bool) -> None:
    tabs = st.tabs(["New menu", "Saved menus", "Samples"])
    with tabs[0]:
        _new_menu_form(has_key)
    with tabs[1]:
        _saved_menus_panel()
    with tabs[2]:
        _sample_gallery()


def _new_menu_form(has_key: bool) -> None:
    """Photo, where, who's eating, then one button. A real three-step sequence."""
    if not has_key:
        st.caption("Reading a new photo needs an API key (see above). Saved menus and "
                   "samples work without one.")
    # Outside the form: a toggle inside a form would only take effect on submit.
    live = has_key and st.toggle("Use the live camera instead of a photo", key="live_camera")
    with st.form("new_menu_form", border=False, enter_to_submit=False):
        st.markdown("**1 · The menu**")
        if live:
            # Opt-in: camera_input asks for camera permission as soon as it is drawn.
            st.camera_input("Point the camera at the menu", key="camera_photo",
                            label_visibility="collapsed")
        else:
            st.file_uploader(
                "Take or upload a photo of the menu",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                key="upload_photo",
                label_visibility="collapsed",
                help="On a phone this opens the camera. A straight-on photo works best.",
            )
        st.markdown("**2 · Where are you eating?**")
        st.text_input(
            "Where are you eating?", key="venue_label", label_visibility="collapsed",
            placeholder="e.g. Canteen 2, noodle stall",
            help="The menu is saved under this name, so next time it opens instantly.",
        )
        st.markdown("**3 · Who's eating**")
        with st.expander(_table_summary(), icon=":material/groups:"):
            _table_fields()
        st.form_submit_button(
            "Read this menu", key="read_menu", type="primary", width="stretch",
            icon=":material/auto_awesome:", on_click=_on_read_new,
            help="About a minute; a big menu (40+ dishes) can take 4 to 5. It is then saved, so next time it opens instantly.",
        )
    error = st.session_state.pop("new_menu_error", None)
    if error:
        st.warning(error, icon=":material/photo_camera:")


def _table_summary() -> str:
    state = st.session_state
    parts = [_plural(int(state.get("party_size", 2)), "person", "people")]
    budget = int(state.get("budget_total", 0) or 0)
    parts.append(f"¥{budget}" if budget else "no budget")
    parts.append(f"spice {int(state.get('spice_tolerance', 1))}/3")
    if state.get("veg_only"):
        parts.append("vegetarian")
    if state.get("avoid"):
        parts.append("avoid " + ", ".join(state["avoid"]))
    if str(state.get("diet_notes", "")).strip():
        parts.append(f"“{str(state['diet_notes']).strip()[:24]}”")
    return ", ".join(parts)


def _seed_table() -> TasteProfile:
    """Pre-fill the table widgets from the saved profile (once per key)."""
    stored, _warnings = _stated_profile()

    def seed(key: str, value: object) -> None:
        if key not in st.session_state:
            st.session_state[key] = value

    seed("party_size", stored.party_size)
    seed("budget_total", int(stored.budget_total or 0))
    seed("spice_tolerance", stored.spice_tolerance)
    seed("spice_learn", stored.spice_tolerance_source == "inferred")
    seed("veg_only", stored.vegetarian_only)
    seed("avoid", list(stored.avoid_allergens))
    seed("adventure", float(stored.adventurousness))
    seed("diet_notes", stored.dietary_notes)
    return stored


def _table_fields() -> None:
    """Party, budget, taste and restrictions. Always rendered inside a form.

    Row by row, so the two sides line up: each row is its own pair of columns.
    """
    left, right = st.columns(2, gap="medium")
    left.number_input("How many people?", 1, 12, key="party_size")
    right.number_input("Total budget in ¥ (0 = no limit)", 0, 5000, step=10,
                       key="budget_total", help="For the whole table, not per person.")
    left, right = st.columns(2, gap="medium")
    left.select_slider("Spice tolerance", options=[0, 1, 2, 3], key="spice_tolerance",
                       format_func=lambda v: f"{SPICE_LABELS[v]} ({v}/3)")
    right.slider("Adventurousness", 0.0, 1.0, key="adventure", step=0.1,
                 help="0 sticks to what you liked before; 1 pushes new dishes up.")
    left, right = st.columns(2, gap="medium")
    left.checkbox(
        "Learn my spice level from what I like", key="spice_learn",
        help="When on, the spice slider is set for you from the dishes you tap "
             "*Liked it* or *Not again* on: like spicy dishes and it goes up, like "
             "mild ones and it goes down. Recent taps count more. Off: your slider wins.",
    )
    right.checkbox("Vegetarian only", key="veg_only")
    left, right = st.columns(2, gap="medium")
    left.multiselect(
        "Allergies / avoid", sorted(set(COMMON_ALLERGENS)), key="avoid",
        help="A dish is hidden only when its allergen list names one of these. "
             "An unlisted allergen means unknown, not safe.",
    )
    right.text_area(
        "Anything else? (e.g. no pork, halal)", key="diet_notes", height=68,
        help="The AI review reads this, and the code then checks its "
             "suggestion against it.",
    )


def _table_editor() -> None:
    """Once a menu is open: one line to change who's eating, with Apply."""
    # A form: nothing re-runs while the diner types; one Apply updates the plan.
    # Without it every keystroke re-ran the page, the expander label (which shows
    # the summary) changed, and the panel folded shut mid-edit.
    with st.expander(f"For {_table_summary()}", icon=":material/groups:"), \
            st.form("table_form", border=False, enter_to_submit=False):
        _table_fields()
        st.form_submit_button("Apply", key="table_apply", type="primary",
                              icon=":material/check:", width="stretch")


def _stated_table(stored: TasteProfile) -> TasteProfile:
    """The profile as the form last submitted it; saved when it changes."""
    stated = TasteProfile(
        party_size=int(st.session_state["party_size"]),
        budget_total=float(st.session_state["budget_total"]) or None,
        spice_tolerance=int(st.session_state["spice_tolerance"]),
        spice_tolerance_source="inferred" if st.session_state["spice_learn"] else "stated",
        vegetarian_only=bool(st.session_state["veg_only"]),
        avoid_allergens=tuple(st.session_state["avoid"]),
        adventurousness=float(st.session_state["adventure"]),
        dietary_notes=str(st.session_state["diet_notes"]).strip(),
    )
    if stated.model_dump(exclude={"updated_at"}) != stored.model_dump(exclude={"updated_at"}):
        warning = save_profile(stated, _data_dir())
        st.session_state["stated"] = stated
        if warning:
            st.session_state.setdefault("data_warnings", []).append(warning)
    return stated


# --------------------------------------------------------------------------- #
# Getting a result: saved, or scanned now
# --------------------------------------------------------------------------- #
def _run_scan(image_bytes: bytes, enrich: bool) -> MenuResult:
    # In a placeholder so the progress box disappears once the menu is read; the
    # header's "Read in Ns" badge already says how long it took.
    slot = st.empty()
    with slot.status("Reading the menu - about a minute, longer for a big menu", expanded=True) as status:
        try:
            result = scan_menu(
                image_bytes,
                enrich=enrich,
                progress=lambda message: status.write(message),
            )
        except Exception as exc:  # a demo should explain, not dump a traceback
            status.update(label="Could not read the menu", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
    slot.empty()
    return result


def _result_for(current: dict, translate: bool, has_key: bool) -> tuple[MenuResult, dict]:
    """The result for the chosen menu, plus where it came from."""
    lib = library()
    if current.get("menu_id") is not None:
        cached = st.session_state.get("scan")
        key = f"saved:{current['menu_id']}"
        if cached and cached["key"] == key:
            return cached["result"], cached["meta"]
        result = lib.load(current["menu_id"])
        if result is None:
            st.error("That saved menu no longer exists.")
            st.stop()
        menu = next(m for m in lib.menus() if m.id == current["menu_id"])
        meta = {"origin": "saved", "restaurant": menu.restaurant, "when": menu.scanned_at,
                "image": lib.image(menu.id), "name": menu.filename}
        st.session_state["scan"] = {"key": key, "result": result, "meta": meta}
        return result, meta

    image_bytes = current["bytes"]
    key = f"{hashlib.sha256(image_bytes).hexdigest()}:{translate}"
    cached = st.session_state.get("scan")
    if cached and cached["key"] == key:
        return cached["result"], cached["meta"]

    found = None if st.session_state.get("force_rescan") else lib.find_photo(image_bytes)
    if found is not None and translate:
        menu, result = found
        meta = {"origin": "saved", "restaurant": menu.restaurant, "when": menu.scanned_at,
                "image": image_bytes, "name": current["name"]}
    else:
        if not has_key:
            st.warning("This photo has not been read before, and reading it needs an API key.")
            st.stop()
        result = _run_scan(image_bytes, translate)
        restaurant = clean_name(
            current.get("restaurant") or st.session_state.get("venue_label", "")
            or f"My menu, {datetime.now():%d %b %H:%M}"
        )
        if result.items and translate and not any("failed" in w.lower() for w in result.warnings):
            lib.save(restaurant, image_bytes, result, filename=current["name"])
        meta = {"origin": "new", "restaurant": restaurant, "when": "",
                "image": image_bytes, "name": current["name"]}
        st.session_state.pop("force_rescan", None)
    st.session_state["scan"] = {"key": key, "result": result, "meta": meta}
    return result, meta


# --------------------------------------------------------------------------- #
# Result header
# --------------------------------------------------------------------------- #
def _header(result: MenuResult, meta: dict, has_key: bool) -> None:
    """Restaurant, what kind of menu it is, and any rule printed on it."""
    stats = summary(result)
    image_bytes = meta.get("image")
    st.markdown(f"## {meta.get('restaurant') or 'This menu'}")
    with st.container(horizontal=True, gap="xsmall", wrap=True):
        # Neutral grey: red is kept for spice and warnings, so it always means "careful".
        st.badge(_plural(stats["items"], "dish", "dishes"), color="gray",
                 icon=":material/restaurant:")
        if stats["priced"]:
            span = (f"¥{stats['price_min']:g}–{stats['price_max']:g}"
                    if stats["priced"] > 1 else f"¥{stats['price_min']:g}")
            st.badge(span, color="gray", icon=":material/payments:")
        else:
            st.badge("no prices printed", color="gray")
        fact = result.metrics.get("fact_check") or {}
        if fact.get("dishes_checked"):
            st.badge(
                "Fact-checked", color="green", icon=":material/fact_check:",
                help="The code compared the AI's guesses with the characters in each dish "
                     "name (辣 = spicy, 肉 = not vegetarian, 花生 = peanut) and corrected "
                     f"{_plural(fact.get('corrections', 0), 'guess', 'guesses')} that disagreed.",
            )
        if meta.get("origin") == "saved":
            st.badge(f"Saved {_when(meta.get('when', ''))}", color="gray",
                     icon=":material/bookmark:")
        else:
            seconds = (stats["total_ms"] or 0) / 1000
            st.badge(f"Read in {seconds:.0f}s", color="gray", icon=":material/timer:")
    for note in result.notes:
        st.info(f"**Menu rule:** {note.get('cn', '')}  \n{note.get('en', '')}",
                icon=":material/info:")
    if result.warnings:
        st.warning("\n\n".join(result.warnings[:3]), icon=":material/warning:")
    if image_bytes:
        # The diner is holding the menu; the photo is a check, not the headline.
        with st.expander("Menu photo", icon=":material/image:"):
            st.image(
                thumbnail(image_bytes, _fit(_display_size(image_bytes) or result.image_size,
                                            900, 900), background=_mat()),
                width="stretch", alt="The menu photo",
            )
            if has_key:
                st.button("Read this photo again", icon=":material/refresh:", key="rescan",
                          on_click=_rescan, type="tertiary",
                          help="Ignore the saved copy and scan the photo again.")


# --------------------------------------------------------------------------- #
# Dishes
# --------------------------------------------------------------------------- #
def _staff_card(item: EnrichedItem, profile: TasteProfile, question: str = "") -> None:
    """Big Chinese text a student can turn the phone around and show."""
    allergen = allergen_in_question(question, profile)
    ask_cn, ask_en = staff_phrase(item, allergen)
    st.html(
        f"""
        <div class="staff-card">
          <div class="big">我要这个：{item.cn}</div>
          <div class="ask">{ask_cn}</div>
          <div class="en">I would like this: {item.dish.en or item.cn}. {ask_en}</div>
        </div>
        """
    )


def _answer_body(item: EnrichedItem, profile: TasteProfile, reasons: tuple,
                 scope: str, client: object | None) -> None:
    key = f"q_{scope}_{item.id}"
    answer_key = (_menu_key(), item.id, scope)
    question = st.text_input("Ask about this dish", key=key,
                             placeholder="Is it spicy? Does it have pork? Is it enough for two?")
    if st.button("Ask", key=f"ask_{scope}_{item.id}", icon=":material/send:"):
        if not question.strip():
            st.caption("Type a question first.")
        else:
            with st.spinner("Thinking"):
                st.session_state.setdefault("answers", {})[answer_key] = ask_about_dish(
                    item, question, profile, client=client, reasons=reasons,
                    language=_settings().target_language,
                )
    answer: Answer | None = st.session_state.get("answers", {}).get(answer_key)
    if answer is not None:
        st.write(answer.text)
        for note in answer.notes:
            st.caption(note)


def _fact_chips(item: EnrichedItem) -> None:
    """The fact check as two quiet chips; the detail is in the chip's tooltip."""
    dish = item.dish
    if dish.checks:
        st.badge("Corrected by check" if any("corrected" in c for c in dish.checks)
                 else "Checked", color="green", icon=":material/fact_check:",
                 help=" ".join(dish.checks))
    if dish.ai_guess:
        st.badge("AI guess: " + ", ".join(dish.ai_guess), color="orange",
                 icon=":material/help:",
                 help="Not printed on the menu. Ask the staff if it matters to you "
                      "(the Show staff card has the question in Chinese).")


def _feedback_buttons(item: EnrichedItem, scope: str, source: str) -> None:
    venue = st.session_state.get("venue", "")
    st.button("Liked it", key=f"like_{scope}_{item.id}", icon=":material/thumb_up:",
              type="tertiary", help="Remember that I liked this",
              on_click=_record_feedback, args=(item, "like", venue, source))
    st.button("Not again", key=f"dislike_{scope}_{item.id}", icon=":material/thumb_down:",
              type="tertiary", help="Remember that I did not",
              on_click=_record_feedback, args=(item, "dislike", venue, source))


def _price_text(item: EnrichedItem) -> str:
    if not item.price_display:
        return ""
    unit = portion_label(item.price_raw)
    return f"{item.price_display} · {unit}" if unit else item.price_display


def _dish_card(item: EnrichedItem, profile: TasteProfile, reasons: tuple = (), *,
               scope: str = "all", source: str = "", client: object | None = None) -> None:
    dish = item.dish
    avoid = set(profile.avoid_allergens)
    with st.container(border=True, height="stretch", gap="small"):
        # A horizontal row, not st.columns: columns stack on a phone and pushed
        # the price onto its own line under the name.
        with st.container(horizontal=True, vertical_alignment="top", gap="small"):
            st.markdown(f"#### {item.cn}", anchors=False, width="stretch")
            if item.price_display:
                st.markdown(f"**{_price_text(item)}**", text_alignment="right")
            else:
                st.badge("no price", color="gray")
        if dish.en:
            st.markdown(f"**{dish.en}**")
        if dish.pinyin:
            st.caption(dish.pinyin)
        if dish.description:
            st.write(dish.description)

        if has_dish_facts(item):
            with st.container(horizontal=True, gap="xsmall", wrap=True):
                if dish.category:
                    st.badge(_cap(dish.category), color="blue")
                st.badge(SPICE_CHIPS[dish.spice_level], color=SPICE_COLOURS[dish.spice_level],
                         icon=":material/local_fire_department:")
                if dish.vegetarian is True:
                    st.badge("Vegetarian", color="green", icon=":material/eco:")
                elif dish.vegetarian is False:
                    st.badge("Meat / fish", color="orange")
                for allergen in dish.allergens[:4]:
                    st.badge(_cap(allergen), color="red" if allergen in avoid else "gray",
                             icon=":material/warning:",
                             help="On your avoid list" if allergen in avoid else "Contains this allergen")
                if len(dish.allergens) > 4:
                    st.badge(f"+{len(dish.allergens) - 4} more", color="gray")
                _fact_chips(item)

        st.space("stretch")
        with st.container(horizontal=True, gap="xsmall", wrap=True):
            _feedback_buttons(item, scope, source)
            with st.popover("Show staff", icon=":material/record_voice_over:"):
                _staff_card(item, profile)
        with st.expander("Details and questions", icon=":material/more_horiz:"):
            if dish.ingredients:
                st.caption("**Likely ingredients (AI):** " + ", ".join(dish.ingredients))
            if dish.price_comment:
                st.caption("**Price:** " + dish.price_comment)
            _answer_body(item, profile, reasons, scope, client)


def _tab_dishes(result: MenuResult, profile: TasteProfile, recs: Recommendation,
                client: object | None) -> None:
    if not result.items:
        st.info("No dishes were found. If the photo is rotated, blurry or very small, "
                "try a straighter shot.")
        return
    query = st.text_input("Find a dish", key="dish_filter", placeholder="noodle, beef, 面…",
                          label_visibility="collapsed")
    items = result.items
    if query.strip():
        needle = query.strip().lower()
        items = [item for item in items if needle in item.cn.lower()
                 or needle in item.dish.en.lower() or needle in (item.dish.category or "").lower()]
        st.caption(f"{_plural(len(items), 'dish', 'dishes')} match “{query.strip()}”.")
    by_id: dict[int, ScoredDish] = {dish.item_id: dish for dish in recs.shortlist}
    for start in range(0, len(items), 2):
        row = st.columns(2, gap="medium")
        for column, item in zip(row, items[start:start + 2]):
            scored = by_id.get(item.id)
            with column:
                _dish_card(item, profile, scored.reasons if scored else (), scope="all",
                           source=result.source, client=client)


# --------------------------------------------------------------------------- #
# Meal plan
# --------------------------------------------------------------------------- #
def _checklist(check: MealCheck) -> None:
    """The code's verdict on a meal: one green line when all is well, reasons when not."""
    if check.passed:
        names = ", ".join(CHECK_LABELS.get(c.name, c.name).lower() for c in check.checks
                          if c.name != "valid dishes")
        st.markdown(f":green[:material/verified: **Checked by the code:** {names}]")
        return
    for item in check.failures():
        st.warning(f"**{CHECK_LABELS.get(item.name, item.name)}:** {item.detail}",
                   icon=":material/error:")
    passed = ", ".join(CHECK_LABELS.get(c.name, c.name).lower() for c in check.checks
                       if c.passed and c.name != "valid dishes")
    if passed:
        st.caption(f":green[:material/check:] Still fine: {passed}")


def _order_list(ids, items_by_id: dict[int, EnrichedItem], why: dict[int, str] | None = None) -> None:
    """The order as a plain list: Chinese name, English, price. No card per dish."""
    st.html(_order_list_html(ids, items_by_id, why))


def _order_list_html(ids, items_by_id: dict[int, EnrichedItem],
                     why: dict[int, str] | None = None) -> str:
    rows = []
    for item_id in ids:
        item = items_by_id.get(item_id)
        if item is None:
            continue
        unit = portion_label(item.price_raw)
        price = html.escape(item.price_display or "no price")
        reason = (why or {}).get(item_id, "")
        rows.append(
            "<li><div>"
            f'<div class="cn">{html.escape(item.cn)}</div>'
            f'<div class="en">{html.escape(item.dish.en or "")}</div>'
            + (f'<div class="why">{html.escape(reason)}</div>' if reason else "")
            + f'</div><div class="price">{price}'
            + (f'<span class="unit">{html.escape(unit)}</span>' if unit else "")
            + "</div></li>"
        )
    return f'<ul class="order-list">{"".join(rows)}</ul>'


def _staff_order(ids, items_by_id: dict[int, EnrichedItem], key: str) -> None:
    """The whole order in big Chinese, to turn the phone round at the counter."""
    names = [items_by_id[i].cn for i in ids if i in items_by_id]
    english = ", ".join(items_by_id[i].dish.en or items_by_id[i].cn
                        for i in ids if i in items_by_id)
    with st.popover("Show order to staff", icon=":material/record_voice_over:",
                    type="primary", width="stretch", key=key):
        items = "".join(f"<li>{html.escape(name)}</li>" for name in names)
        st.html(
            '<div class="staff-card"><div class="ask">你好！我们要点：</div>'
            f'<ol>{items}</ol><div class="ask">谢谢！</div>'
            f'<div class="en">Hello! We would like: {html.escape(english)}. Thank you!</div></div>'
        )


def _review_section(result: MenuResult, profile: TasteProfile, recs: Recommendation,
                    items_by_id: dict[int, EnrichedItem], has_key: bool) -> None:
    st.markdown("#### Want a second opinion?")
    st.caption(
        "The AI reads your notes (like “halal”) and the menu's own rules, and may suggest "
        "a better meal from this menu. You only see it if the code confirms it still fits "
        "your budget and restrictions."
    )
    review_key = ("review", _menu_key(), profile.model_dump_json(exclude={"updated_at"}),
                  tuple(slot.item_id for slot in recs.plan.slots))
    if st.button("Ask the AI to review this meal", icon=":material/auto_awesome:",
                 key="review_btn", disabled=not has_key or not recs.plan.slots):
        with st.spinner("The AI is reviewing the meal, then the code re-checks it (up to a minute)"):
            st.session_state.setdefault("answers", {})[review_key] = review_plan(
                recs.plan, result.items, profile, _review_client(_settings()),
                menu_notes=result.notes,
            )
    outcome: ReviewOutcome | None = st.session_state.get("answers", {}).get(review_key)
    if outcome is None:
        return
    if outcome.verdict == "keep":
        st.success(f"**The AI would keep this meal.** {outcome.reason}", icon=":material/thumb_up:")
    elif outcome.verdict == "change" and outcome.accepted and outcome.check is not None:
        with st.container(border=True):
            st.markdown("**The AI suggests this instead**")
            st.write(outcome.reason)
            total = f"¥{outcome.check.total:g}" if outcome.check.total is not None else "Price unknown"
            st.html(f'<div class="order-sum"><span class="total">{total}</span>'
                    f'<span class="meta">{_plural(len(outcome.proposed_ids), "dish", "dishes")}'
                    "</span></div>")
            _order_list(outcome.proposed_ids, items_by_id)
            _checklist(outcome.check)
            if outcome.attempts > 1:
                st.caption("The code rejected the AI's first try and sent it back with the "
                           "reasons; this is its corrected suggestion.")
            _staff_order(outcome.proposed_ids, items_by_id, key="staff_order_ai")
    elif outcome.verdict == "rejected":
        st.warning(
            "The AI suggested a different meal, but the code rejected it twice, so the "
            "order above stands.", icon=":material/gpp_bad:",
        )
        if outcome.check is not None:
            _checklist(outcome.check)
    else:
        st.info(outcome.reason or "The AI review is unavailable right now.")
    st.caption(f"Review took {outcome.ms / 1000:.0f}s.")


def _tab_plan(result: MenuResult, profile: TasteProfile, recs: Recommendation,
              client: object | None, has_key: bool) -> None:
    if not result.items:
        st.info("No dishes were read from this photo, so there is nothing to order.")
        return
    plan = recs.plan
    if not plan.slots:
        st.info("Nothing fits your table on this menu. Loosen a restriction under "
                "*For …* above to see options.")
        for note in plan.notes:
            st.caption(note)
        return

    items_by_id = {item.id: item for item in result.items}
    ids = tuple(slot.item_id for slot in plan.slots)
    st.markdown(f"#### Your order for {_plural(profile.party_size, 'person', 'people')}")
    total = f"¥{plan.total_known:g}" if plan.total_known is not None else "Price unknown"
    meta = [_plural(len(plan.slots), "dish", "dishes")]
    if plan.per_head is not None:
        meta.append(f"¥{plan.per_head:g} each")
    if plan.budget:
        meta.append(f"budget ¥{plan.budget:g}")
    if plan.unpriced_count:
        meta.append(f"{plan.unpriced_count} without a printed price")

    # Problems go above the slip, where they cannot be missed; an all-clear goes
    # under it as one quiet line.
    check = check_meal(list(ids), result.items, profile)
    if not check.passed:
        _checklist(check)
    if recs.unknown_allergen_ids and profile.avoid_allergens:
        st.warning("Some dishes list no allergens. That means unknown, not safe: ask the "
                   "staff before ordering.", icon=":material/warning:")

    scored = {dish.item_id: dish for dish in recs.shortlist}
    why = {
        i: next((r.text for r in scored[i].reasons
                 if r.polarity == "pro" and r.component != "budget"), "")
        for i in ids if i in scored
    }
    st.html(
        '<div class="slip"><div class="slip-head">'
        f'<span class="total">{html.escape(total)}</span>'
        f'<span class="meta">{html.escape(", ".join(meta))}</span></div>'
        f"{_order_list_html(ids, items_by_id, why)}</div>"
    )
    if check.passed:
        _checklist(check)
    _staff_order(ids, items_by_id, key="staff_order")
    # Likes from the order itself, so "Your taste" learns without opening All dishes.
    with st.expander("Ate it? Tell us what you liked", icon=":material/thumb_up:"):
        st.caption("Your next meal plans, at every restaurant, use these taps.")
        for i in ids:
            item = items_by_id[i]
            with st.container(horizontal=True, vertical_alignment="center", gap="small",
                              wrap=True):
                st.markdown(f"**{item.cn}** {item.dish.en or ''}", width="stretch")
                _feedback_buttons(item, "plan", result.source)
    notes = [n for n in plan.notes if "allergen" not in n]
    if notes:
        st.caption(" ".join(notes))

    st.space("small")
    _review_section(result, profile, recs, items_by_id, has_key)

    planned = set(ids)
    others = [dish for dish in recs.shortlist if dish.item_id not in planned][:6]
    if others:
        with st.expander("Other good options", icon=":material/list:"):
            _order_list(tuple(d.item_id for d in others), items_by_id,
                        {d.item_id: next((r.text for r in d.reasons
                                          if r.polarity == "pro" and r.component != "budget"), "")
                         for d in others})

    with st.expander("Ask a question about this menu", icon=":material/forum:"):
        question = st.text_input("Your question", key="menu_q", label_visibility="collapsed",
                                 placeholder="Which dish is the mildest? What is good for four people?")
        menu_answer_key = ("menu", _menu_key())
        if st.button("Ask", key="menu_ask", icon=":material/send:"):
            if question.strip():
                with st.spinner("Thinking"):
                    st.session_state.setdefault("answers", {})[menu_answer_key] = ask_about_menu(
                        question, result, profile, recs, client=client,
                        language=_settings().target_language,
                    )
            else:
                st.caption("Type a question first.")
        menu_answer: Answer | None = st.session_state.get("answers", {}).get(menu_answer_key)
        if menu_answer is not None:
            st.write(menu_answer.text)


# --------------------------------------------------------------------------- #
# Table and "how it was read"
# --------------------------------------------------------------------------- #
def _tab_table(result: MenuResult) -> None:
    frame = items_dataframe(result)
    if frame.empty:
        st.info("No items to tabulate.")
        return
    config: dict[str, object] = {}
    if "#" in frame.columns:
        config["#"] = st.column_config.NumberColumn(width="small")
    if "Price (CNY)" in frame.columns:
        config["Price (CNY)"] = st.column_config.NumberColumn(format="¥%.2f", width="small")
    on_screen = [c for c in ("#", "Chinese", "English", "Price (CNY)", "Category", "Spice",
                             "Vegetarian") if c in frame.columns]
    st.dataframe(frame, hide_index=True, width="stretch", column_config=config,
                 column_order=on_screen or None)
    left, right = st.columns(2)
    stem = Path(result.source).stem or "menu"
    left.download_button("Download CSV", to_csv_bytes(result), file_name=f"{stem}.csv",
                         mime="text/csv", width="stretch", icon=":material/table_view:")
    right.download_button(
        "Download JSON",
        json.dumps(result.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"{stem}.json", mime="application/json", width="stretch",
        icon=":material/data_object:",
    )


def _tab_how(result: MenuResult, image_bytes: bytes | None) -> None:
    stats = summary(result)
    fact = result.metrics.get("fact_check") or {}
    st.markdown(f"**1. Reading.** The vision model ({result.llm_model or 'not called'}) "
                "read the photo and explained every dish in one call.")
    st.markdown(
        f"**2. Filtering.** Kept {_plural(stats['items'], 'dish', 'dishes')}, set aside "
        f"{_plural(stats['rejected'], 'line')} that are not food (headings, shop name, "
        "watermarks, app buttons)."
    )
    if fact.get("dishes_checked"):
        st.markdown(
            f"**3. Fact check.** {fact['dishes_checked']} dishes checked against the "
            f"characters in their names: {fact.get('confirmed', 0)} AI claims confirmed, "
            f"{fact.get('corrections', 0)} corrected, {fact.get('guesses', 0)} left marked "
            "as *AI guess* because nothing on the menu backs them up."
        )
    st.markdown("**4. Prices and plan.** Prices are parsed and compared by code, not by "
                "the AI, and the meal plan is built and checked by rules.")

    frame = rejected_dataframe(result)
    if not frame.empty:
        with st.expander(f"Lines set aside ({len(frame)})"):
            st.dataframe(frame, hide_index=True, width="stretch")
    categories = pd.Series([i.dish.category.strip().lower() for i in result.items
                            if i.dish.category.strip()]).value_counts()
    if len(categories) >= 2:
        with st.expander("What kind of menu is this?"):
            st.bar_chart(categories, horizontal=True, height=min(60 + 28 * len(categories), 260))
    with st.expander("Timings, tokens and warnings"):
        st.json(result.metrics)
        for warning in result.warnings:
            st.warning(warning)
    with st.expander("Full JSON"):
        st.json(result.model_dump())


# --------------------------------------------------------------------------- #
# Sidebar: advanced options and memory
# --------------------------------------------------------------------------- #
def _advanced_sidebar(settings: Settings) -> bool:
    with st.sidebar:
        st.subheader("Settings", icon=":material/tune:", divider=False)
        translate = st.toggle(
            "Translate and explain dishes", value=True,
            help="On (normal): the AI reads the menu and also translates each dish, "
                 "explains it, and guesses spice, meat and allergens, so you get a meal "
                 "plan. Off: Chinese names and prices only. Faster, but no meal plan, and "
                 "the scan is not saved.",
        )
        with st.expander("Model details", icon=":material/memory:"):
            if settings.llm_api_key:
                st.caption(f"Reader `{settings.vision_model}` · review and answers "
                           f"`{settings.llm_model}` at `{settings.llm_base_url}`")
            else:
                st.caption("No API key set: saved menus and samples only.")
    return translate


def _memory_sidebar(stated: TasteProfile) -> None:
    events = _events()
    derived = derive_profile(events, stated)
    with st.sidebar:
        st.subheader("Your taste", icon=":material/favorite:", divider=False)
        if st.session_state.get("last_feedback"):
            st.success(st.session_state["last_feedback"], icon=":material/check:")
        if not events:
            st.caption("Nothing yet. Tap *Liked it* or *Not again* on a dish; future meal "
                       "plans at every restaurant use it.")
            return
        st.caption(f"{_plural(len(events), 'reaction')} remembered, across every restaurant.")
        if derived.liked_ingredients:
            with st.container(horizontal=True, gap="xsmall", wrap=True):
                st.badge("likes", color="green", icon=":material/thumb_up:")
                for ingredient in derived.liked_ingredients[:5]:
                    st.badge(ingredient, color="green")
        if derived.disliked_ingredients:
            with st.container(horizontal=True, gap="xsmall", wrap=True):
                st.badge("avoids", color="red", icon=":material/thumb_down:")
                for ingredient in derived.disliked_ingredients[:5]:
                    st.badge(ingredient, color="red")
        if derived.inferred_spice is not None and stated.spice_tolerance_source == "stated":
            st.caption(f"Your taps suggest spice {derived.inferred_spice}/3.")
        if st.button("Forget what I liked", key="forget", icon=":material/delete:"):
            warning = clear_history(_data_dir())
            st.session_state["events"] = []
            st.session_state["answers"] = {}
            st.session_state.pop("last_feedback", None)
            if warning:
                st.session_state.setdefault("data_warnings", []).append(warning)
            st.rerun()


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def main() -> None:
    settings = _settings()
    has_key = bool(settings.llm_api_key)

    current = st.session_state.get("current")
    _brand(compact=bool(current))
    translate = _advanced_sidebar(settings)
    if not has_key:
        _setup_notice()
    stored = _seed_table()
    if current:
        _table_editor()
    else:
        _menu_input(has_key)
    stated = _stated_table(stored)
    _memory_sidebar(stated)
    for warning in st.session_state.get("data_warnings", []):
        st.sidebar.warning(warning)
    if library().warning:
        st.sidebar.warning(library().warning)

    if not current:
        return

    result, meta = _result_for(current, translate, has_key)
    st.session_state["venue"] = venue_key(result, meta.get("restaurant", ""))

    events = _events()
    profile = derive_profile(events, stated)
    recs = build_plan(result.items, profile, events, shortlist_size=settings.recommend_shortlist)
    client = text_client(settings)

    _header(result, meta, has_key)
    tabs = st.tabs(["Your order", "All dishes", "Prices", "How it works"])
    with tabs[0]:
        _tab_plan(result, profile, recs, client, has_key)
    with tabs[1]:
        _tab_dishes(result, profile, recs, client)
    with tabs[2]:
        _tab_table(result)
    with tabs[3]:
        _tab_how(result, meta.get("image"))


if __name__ == "__main__":
    main()
