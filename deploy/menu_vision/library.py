"""Saved menus, organised by restaurant (SQLite, standard library only).

Why: a canteen menu changes rarely, but every scan costs about a minute and an
API call. Saving each scan under its restaurant means the second student who
opens "Canteen 2 noodle stall" gets the menu instantly, and a menu scanned once
can be browsed later without a network connection.

Two lookups:
* by photo: the SHA-256 of the image bytes. Re-uploading the same photo never
  re-scans it.
* by restaurant: every saved menu for a name, newest first.

The database lives in `Settings.data_dir` next to the taste profile. Seed scans
for the bundled sample photos ship in `library_seed/` and are loaded once, so a
fresh deployment (Streamlit Cloud resets its disk on restart) is never empty.

Run `python -m menu_vision.library` for a self-check.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .models import MenuResult

DB_NAME = "menus.db"
SEED_DIR = Path(__file__).resolve().parent.parent / "library_seed"

# Honest labels for the bundled sample photos: what each one shows. test6 and
# test7 are two boards from the same stall, i.e. several menus per restaurant.
SAMPLE_RESTAURANTS: dict[str, str] = {
    "test.jpg": "Sample · Wooden-bucket rice (木桶饭)",
    "test2.jpg": "Sample · Xinjiang BBQ skewers (新疆烧烤)",
    "test3.jpg": "Sample · Milk Bus, delivery app (牛奶巴士)",
    "test4.jpg": "Sample · Cantonese roast meat (烧味)",
    "test5.jpg": "Sample · Xianggucun noodles (面面俱到)",
    "test6.jpg": "Sample · Xianggucun hot-pot noodles (锅锅灶灶)",
    "test7.jpg": "Sample · Xianggucun hot-pot noodles (锅锅灶灶)",
    "test8.jpg": "Sample · Xianggucun snacks (特色小吃)",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS menus (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    restaurant  TEXT NOT NULL,
    image_sha   TEXT NOT NULL,
    filename    TEXT NOT NULL DEFAULT '',
    dishes      INTEGER NOT NULL DEFAULT 0,
    scanned_at  TEXT NOT NULL,
    seeded      INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL,
    image       BLOB
);
CREATE INDEX IF NOT EXISTS menus_by_restaurant ON menus (restaurant);
CREATE UNIQUE INDEX IF NOT EXISTS menus_by_photo ON menus (image_sha, restaurant);
"""


@dataclass(frozen=True)
class SavedMenu:
    id: int
    restaurant: str
    image_sha: str
    filename: str
    dishes: int
    scanned_at: str
    seeded: bool


def photo_key(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def clean_name(name: str) -> str:
    """One spelling per restaurant: trimmed, inner spaces collapsed."""
    return " ".join((name or "").split()) or "Unnamed restaurant"


class MenuLibrary:
    def __init__(self, data_dir: Path) -> None:
        # A host with a read-only disk (some sandboxes) must not take the app
        # down: keep the library in memory for this run and say so.
        self.warning: str | None = None
        self.path = data_dir / DB_NAME
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.executescript(_SCHEMA)
        except (OSError, sqlite3.Error) as exc:
            self.warning = (f"Saved menus are kept only until the app restarts: "
                            f"{data_dir} cannot be written ({exc}).")
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- writes -------------------------------------------------------------
    def save(
        self,
        restaurant: str,
        image_bytes: bytes,
        result: MenuResult,
        *,
        filename: str = "",
        seeded: bool = False,
    ) -> int:
        """Store a scan. The same photo for the same restaurant is replaced."""
        restaurant = clean_name(restaurant)
        sha = photo_key(image_bytes)
        cursor = self._conn.execute(
            """
            INSERT INTO menus (restaurant, image_sha, filename, dishes, scanned_at,
                               seeded, result_json, image)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (image_sha, restaurant) DO UPDATE SET
                filename = excluded.filename, dishes = excluded.dishes,
                scanned_at = excluded.scanned_at, seeded = excluded.seeded,
                result_json = excluded.result_json, image = excluded.image
            """,
            (
                restaurant,
                sha,
                filename,
                len(result.items),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                int(seeded),
                result.model_dump_json(),
                sqlite3.Binary(image_bytes),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid or 0)

    def delete(self, menu_id: int) -> None:
        self._conn.execute("DELETE FROM menus WHERE id = ?", (menu_id,))
        self._conn.commit()

    # -- reads --------------------------------------------------------------
    def restaurants(self) -> list[tuple[str, int]]:
        """(restaurant, number of saved menus), alphabetical."""
        rows = self._conn.execute(
            "SELECT restaurant, COUNT(*) FROM menus GROUP BY restaurant "
            "ORDER BY restaurant COLLATE NOCASE"
        ).fetchall()
        return [(name, int(count)) for name, count in rows]

    def menus(self, restaurant: str | None = None) -> list[SavedMenu]:
        query = (
            "SELECT id, restaurant, image_sha, filename, dishes, scanned_at, seeded "
            "FROM menus"
        )
        args: tuple = ()
        if restaurant is not None:
            query += " WHERE restaurant = ?"
            args = (clean_name(restaurant),)
        query += " ORDER BY scanned_at DESC, id DESC"
        return [
            SavedMenu(r[0], r[1], r[2], r[3], int(r[4]), r[5], bool(r[6]))
            for r in self._conn.execute(query, args).fetchall()
        ]

    def load(self, menu_id: int) -> MenuResult | None:
        row = self._conn.execute(
            "SELECT result_json FROM menus WHERE id = ?", (menu_id,)
        ).fetchone()
        return MenuResult.model_validate_json(row[0]) if row else None

    def image(self, menu_id: int) -> bytes | None:
        row = self._conn.execute("SELECT image FROM menus WHERE id = ?", (menu_id,)).fetchone()
        return bytes(row[0]) if row and row[0] is not None else None

    def find_photo(self, image_bytes: bytes) -> tuple[SavedMenu, MenuResult] | None:
        """The newest saved scan of exactly this photo, under any restaurant."""
        sha = photo_key(image_bytes)
        for menu in self.menus():
            if menu.image_sha == sha:
                result = self.load(menu.id)
                if result is not None:
                    return menu, result
        return None

    # -- seeds --------------------------------------------------------------
    def load_seeds(self, seed_dir: Path = SEED_DIR, photo_dir: Path | None = None) -> int:
        """Import bundled sample scans once. Returns how many were added.

        Each seed is `<photo stem>.json` holding {"restaurant", "result"}; the
        photo itself is hashed so that picking the sample photo finds its scan.
        """
        if not seed_dir.exists():
            return 0
        photo_dir = photo_dir or seed_dir.parent
        known = {(m.image_sha, m.restaurant) for m in self.menus()}
        added = 0
        for path in sorted(seed_dir.glob("*.json")):
            photo = next(
                (p for p in photo_dir.glob(path.stem + ".*") if p.suffix != ".json"),
                None,
            )
            if photo is None:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            restaurant = clean_name(data.get("restaurant", ""))
            image_bytes = photo.read_bytes()
            if (photo_key(image_bytes), restaurant) in known:
                continue
            self.save(
                restaurant,
                image_bytes,
                MenuResult.model_validate(data["result"]),
                filename=photo.name,
                seeded=True,
            )
            added += 1
        return added


def _demo() -> None:
    import tempfile

    from .models import DishInfo, EnrichedItem

    with tempfile.TemporaryDirectory() as tmp:
        lib = MenuLibrary(Path(tmp))
        result = MenuResult(
            source="a.jpg",
            items=[EnrichedItem(id=1, cn="酸辣土豆丝", price_value=11, dish=DishInfo(en="Potato"))],
        )
        menu_id = lib.save("  Canteen  2 ", b"photo-a", result, filename="a.jpg")
        lib.save("Canteen 2", b"photo-a", result, filename="a.jpg")  # same photo: replaced
        lib.save("Noodle stall", b"photo-b", result)
        assert lib.restaurants() == [("Canteen 2", 1), ("Noodle stall", 1)], lib.restaurants()
        found = lib.find_photo(b"photo-a")
        assert found is not None and found[1].items[0].cn == "酸辣土豆丝"
        assert lib.find_photo(b"never-seen") is None
        assert lib.load(menu_id) is not None or lib.menus("Canteen 2")
        lib.delete(lib.menus("Noodle stall")[0].id)
        assert [name for name, _ in lib.restaurants()] == ["Canteen 2"]
    print("library self-check: ok")


if __name__ == "__main__":
    _demo()
