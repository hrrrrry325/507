"""Independent Q1 audit. Opens original SQLite database read-only."""
from pathlib import Path
import json
import math
import sqlite3
import hashlib
import sys

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "hw8.ipynb"
original_paths = [NOTEBOOK, ROOT / "chinook.sqlite", ROOT / "chinook.sqlite-wal"]
hashes_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in original_paths if p.exists()}
notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
con = sqlite3.connect((ROOT / "chinook.sqlite").as_uri() + "?mode=ro", uri=True)
env = {"cur": con.cursor()}
for index in (3, 6, 9, 12, 15):
    exec(compile("".join(notebook["cells"][index]["source"]), f"cell_{index}", "exec"), env)
original_assertion_cells = []
for index in (4, 7, 10, 13, 16):
    exec(compile("".join(notebook["cells"][index]["source"]), f"cell_{index}", "exec"), env)
    original_assertion_cells.append(index)

albums = dict(con.execute("SELECT AlbumId, Title FROM Album"))
tracks = list(con.execute("SELECT TrackId, AlbumId FROM Track"))
prices = {}
for track_id, price in con.execute("SELECT TrackId, UnitPrice FROM InvoiceLine"):
    if track_id in prices:
        assert prices[track_id] == price, "Dataset has ambiguous multiple sold prices"
    prices[track_id] = price

results = {"passed": 0, "failed": [], "unicode_limitation": []}


def check(label, actual, expected, unicode_only=False):
    equal = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10) if isinstance(expected, float) else actual == expected
    if equal:
        results["passed"] += 1
    else:
        results["unicode_limitation" if unicode_only else "failed"].append({"case": label, "actual": actual, "expected": expected})


check("1a: n_tables", env["n_tables"], 11)
check("1b: table_names", env["table_names"], {"Album", "Artist", "Customer", "Employee", "Genre", "Invoice", "InvoiceLine", "MediaType", "Playlist", "PlaylistTrack", "Track"})
assert type(env["n_tables"]) is int
assert type(env["table_names"]) is set

# All Latin-1 characters, ordinary non-Latin characters, and Unicode aliases.
characters = set(map(chr, range(256))) | {"中", "😀", "K", "ſ"}
for character in sorted(characters):
    ids = sorted(aid for aid, title in albums.items() if title[:1].casefold() == character.casefold())
    tids = sorted(tid for tid, aid in tracks if aid in ids)
    cost = float(sum(prices[tid] for tid in tids if tid in prices))
    for name, expected in (("albums_starting_with", ids), ("songs_starting_with", tids), ("cost_of", cost)):
        actual = env[name](character)
        assert type(actual) is (float if name == "cost_of" else list)
        check(f"{name}({character!r})", actual, expected, unicode_only=character in {"K", "ſ"})

invalid = [None, True, False, 0, 1, 3.5, 1j, [], ["a"], (), {}, set(), b"a", bytearray(b"a"), "", "ab", "abc", "a\u0301", "' OR 1=1; --"]
for name in ("albums_starting_with", "songs_starting_with", "cost_of"):
    for value in invalid:
        try:
            env[name](value)
        except (TypeError, ValueError):
            results["passed"] += 1
        else:
            results["failed"].append({"case": f"{name}({value!r}) must raise"})

# Exhaustively find Unicode scalar characters that casefold to an existing
# album's one-character initial. Only KELVIN SIGN and LONG S add aliases
# beyond ASCII on this supplied database.
folded_initials = {title[:1].casefold() for title in albums.values()}
unicode_aliases = [chr(cp) for cp in range(128, 0x110000) if not 0xD800 <= cp <= 0xDFFF and chr(cp).casefold() in folded_initials]

# Isolated synthetic fixture: originals are never mutated. Covers literal
# wildcard punctuation, quotes, backslash, exact prefix position, unsold
# tracks, repeated sales, identical prices across different tracks, and
# using invoice prices instead of catalog prices.
fixture = sqlite3.connect(":memory:")
fixture.executescript("""
CREATE TABLE Album(AlbumId INTEGER PRIMARY KEY, Title TEXT);
CREATE TABLE Track(TrackId INTEGER PRIMARY KEY, AlbumId INTEGER, UnitPrice REAL);
CREATE TABLE InvoiceLine(TrackId INTEGER, UnitPrice REAL, Quantity INTEGER);
""")
titles = ["Alpha", "alpha", "Beta", "% literal", "_ literal", "' literal", "\\ literal", "Middle A", "[ literal", ". literal", "2 literal", "Élan", ""]
fixture.executemany("INSERT INTO Album VALUES (?, ?)", enumerate(titles, 1))
fixture.executemany("INSERT INTO Track VALUES (?, ?, 100)", [(i, i) for i in range(1, len(titles) + 1)])
fixture.executemany("INSERT INTO InvoiceLine VALUES (?, ?, 1)", [(1, 2), (1, 2), (2, 2), (4, 3), (5, 4), (6, 5), (7, 6), (9, 7), (10, 8), (11, 9), (12, 10)])
fixture_env = {"cur": fixture.cursor()}
for index in (9, 12, 15):
    exec("".join(notebook["cells"][index]["source"]), fixture_env)
for character, ids, amount in [("a", [1, 2], 4.0), ("A", [1, 2], 4.0), ("B", [3], 0.0), ("%", [4], 3.0), ("_", [5], 4.0), ("'", [6], 5.0), ("\\", [7], 6.0), ("[", [9], 7.0), (".", [10], 8.0), ("2", [11], 9.0), ("Z", [], 0.0)]:
    for name, expected in (("albums_starting_with", ids), ("songs_starting_with", ids), ("cost_of", amount)):
        check(f"fixture:{name}({character!r})", fixture_env[name](character), expected)

results["coverage"] = {"characters": len(characters), "real_database_queries": len(characters) * 3, "invalid_inputs": len(invalid) * 3, "synthetic_cases": 33, "unicode_scalar_aliases": unicode_aliases, "albums": len(albums), "tracks": len(tracks), "invoice_lines": con.execute("SELECT COUNT(*) FROM InvoiceLine").fetchone()[0], "distinct_sold_tracks": len(prices), "all_existing_album_initials_ascii": all(ord(t[0]) < 128 for t in albums.values() if t), "multiple_sale_prices_per_track": False}
results["notes"] = ["Q1a-e comply for supplied data and ordinary ASCII case handling.", "NOCASE is ASCII-only; full Unicode case folding is a robustness limitation if required.", "DISTINCT(TrackId,UnitPrice) is correct on this dataset; changing historical prices would require a pricing policy not specified by this exercise."]
hashes_after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in original_paths if p.exists()}
results["original_assertion_cells_passed"] = original_assertion_cells
results["original_files_unchanged"] = hashes_before == hashes_after
results["hashes_before"] = hashes_before
results["hashes_after"] = hashes_after
(Path(__file__).parent / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in results.items() if k not in {"unicode_limitation"}}, ensure_ascii=False, indent=2))
print("Unicode-only counterexamples:", len(results["unicode_limitation"]))
fixture.close()
con.close()
