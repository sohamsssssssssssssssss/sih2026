"""Local hand-labelling page for the India land-cover gate (127.0.0.1 only, stdlib)."""

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import webbrowser

from core.tools.landcover import CLASSES

from . import sheet
from .select import load_chip_ids


ROOT = Path(__file__).resolve().parents[2]
SHARE = Path.home() / "sih2026-india-gate/labels/india-gate/share/sam"
MANIFEST = ROOT / "docs/india-gate/chip-centres-v2.json"
GUIDE = ROOT / "docs/india-gate/LABELLER-GUIDE.md"
PAGE = Path(__file__).with_name("label_page.html")
LABELLER = "sam"
PORT = 8753
# The frozen build record pinned by gate v2 (local, not in git): which chips have images, and their hashes.
RECORD_SHA = "c83232fa73024671749fbbccfb68a6797fe7dbc86ca6eeb7885cb720792aeed7"
NO_IMAGE = "No qualifying image for this centre (no preview pair in the share)."


def read_guide(path=GUIDE):
    """The guide's class table and labelling rules, verbatim apart from markdown markers."""
    text = Path(path).read_text(encoding="utf-8")
    plain = lambda s: s.replace("`", "").replace("**", "").strip()
    lines = text.splitlines()
    table = [[plain(cell) for cell in line.strip().strip("|").split("|")]
             for line in lines if line.startswith(("| Class ID", "| `"))]
    rules = [plain(line.removeprefix("- ")) for line in lines
             if line.startswith(("- **Presence.", "- **Dominant class.",
                                 "- **Cloud or missing", "- **Time.", "Bare ground"))]
    if [row[0] for row in table[1:]] != list(CLASSES) or len(rules) != 5:
        raise ValueError(f"{path}: cannot read the class definitions")
    return {"table": table, "rules": rules}


def is_done(row):
    """The gate's completeness rule. A blank dominant class is a legal answer."""
    presence = [row[field] for field in sheet.PRESENCE]
    dominant = row["dominant_class"]
    if row["cloud_or_nodata"] == "1":
        return not any(presence) and not dominant and bool(row["note"].strip())
    return (row["cloud_or_nodata"] == "0" and all(v in ("1", "0", "?") for v in presence)
            and (not dominant or (dominant in CLASSES and row[f"{dominant}_present"] == "1")))


def apply(row, op, value):
    """Return a copy of row with one edit applied under the gate's rules."""
    row = dict(row)
    excluded = row["cloud_or_nodata"] == "1"
    if op in ("cycle", "dominant"):
        if value not in CLASSES:
            raise ValueError("Unknown class")
        if excluded:
            raise ValueError("Class cells are locked: this chip is marked cloud / no data")
    if op == "cycle":
        field = f"{value}_present"
        row[field] = {"": "1", "1": "0", "0": "?", "?": "1"}[row[field]]
        if row["dominant_class"] == value and row[field] != "1":
            row["dominant_class"] = ""
    elif op == "dominant":
        if row["dominant_class"] == value:
            row["dominant_class"] = ""
        elif row[f"{value}_present"] != "1":
            raise ValueError(f"Dominant must be a class marked 1; {value} is not")
        else:
            row["dominant_class"] = value
    elif op == "exclude":  # one edit, so the cells are never wiped without a reason for this exclusion
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Type the reason this chip is excluded")
        row.update(dict.fromkeys((*sheet.PRESENCE, "dominant_class"), ""),
                   cloud_or_nodata="1", note=value.strip())
    elif op == "cloud":
        if value != "0":
            raise ValueError("Exclude a chip with a reason")
        row["cloud_or_nodata"] = value
    elif op == "note":
        if not isinstance(value, str):
            raise ValueError("Note must be text")
        row["note"] = value
    else:
        raise ValueError("Unknown edit")
    return row


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != sheet.COLUMNS:
            raise ValueError(f"{path}: columns differ from the registered columns")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: a row has the wrong number of fields")
    return rows


def write_temp(directory, text):
    directory.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def write_atomic(path, text):
    temporary = write_temp(path.parent, text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def check_images(share, ids, record, pinned):
    """Match the share against the build record, so a partial copy can never exclude a real chip."""
    data = Path(record).read_bytes()
    if pinned and hashlib.sha256(data).hexdigest() != RECORD_SHA:
        raise ValueError(f"{record} is not the build record pinned by the gate")
    entries = {row["chip_id"]: row for row in csv.DictReader(io.StringIO(data.decode("utf-8")))}
    images, missing, bad = {}, set(), []
    for chip in ids:
        status = entries.get(chip, {}).get("status")
        pair = {kind: share / f"{chip}_{kind}.png" for kind in ("rgb", "fc")}
        if status == "ok":
            images[chip] = pair
            bad += [path.name for kind, path in pair.items() if not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != entries[chip][f"{kind}_sha256"]]
        elif status == "excluded":
            missing.add(chip)
            bad += [path.name for path in pair.values() if path.exists()]
        else:
            raise ValueError(f"{chip}: not in the build record")
    if bad:
        raise ValueError(f"{len(bad)} images in {share} are missing, changed or unexpected "
                         f"(first: {bad[0]}). Copy the share again.")
    return images, missing


def csv_text(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=sheet.COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


class Labels:
    """Loading creates no files; only save() and finish() write."""

    def __init__(self, share=SHARE, out=None, manifest=MANIFEST, record=None, lock=False):
        share = Path(share).resolve()
        record = record or share.parents[3] / "data/india-gate/build_manifest.csv"
        # Derived from the share so a run on a copy can never write into the real folder.
        out = Path(out).resolve() if out else share.parent.parent / "v1"
        self.blank = share / f"{LABELLER}.csv"
        self.working = out / f"{LABELLER}.working.csv"
        self.backups = out / "backups"
        self.final = out / f"{LABELLER}.csv"
        self.sha = out / f"{LABELLER}.csv.sha256"
        if share == out:
            raise ValueError("The output folder must not be the share folder")

        blank = read_csv(self.blank)
        ids = [row["chip_id"] for row in blank]
        self.ids = load_chip_ids(manifest)
        if len(ids) != len(set(ids)) or set(ids) != set(self.ids):
            raise ValueError("The blank CSV does not hold exactly the registered chip IDs")
        if any(row["labeller"] != LABELLER or any(row[f] for f in sheet.COLUMNS[2:]) for row in blank):
            raise ValueError(f"{self.blank} is not a blank sheet for {LABELLER}")

        self.images, missing = check_images(share, ids, record, Path(manifest).resolve() == MANIFEST)
        if lock:  # held until the process exits; released by the OS even after a crash
            out.mkdir(parents=True, exist_ok=True)
            self.lock_file = open(out / f"{LABELLER}.working.lock", "a")
            try:
                fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("The labelling page is already running on this folder") from None

        if self.working.exists():
            rows = read_csv(self.working)
            if [row["chip_id"] for row in rows] != ids:
                raise ValueError(f"{self.working} is damaged; restore a copy from {self.backups}")
            if {row["chip_id"] for row in rows if row["note"] == NO_IMAGE} != missing:
                raise ValueError("The set of chips without images changed since labelling started")
        else:
            if any(self.backups.glob("*.csv")):
                raise ValueError(f"{self.working} is missing but backups exist in {self.backups}; "
                                 "copy the newest one back")
            rows = blank
            for row in rows:
                if row["chip_id"] in missing:
                    row.update(cloud_or_nodata="1", note=NO_IMAGE)
        self.rows = {row["chip_id"]: row for row in rows}
        # min(): after an older working file is restored, later milestones are backed up again.
        self.edited, self.backed_up = None, min(len(list(self.backups.glob("*.csv"))), self.done // 25)

    @property
    def done(self):
        return sum(is_done(self.rows[chip]) for chip in self.images)

    @property
    def locked(self):
        return self.final.exists()

    @property
    def revision(self):
        return hashlib.sha256(csv_text(self.rows.values()).encode()).hexdigest()[:16]

    def lock_notice(self):
        try:
            filled = any(row[f] for row in read_csv(self.final) for f in sheet.COLUMNS[2:])
            holds = "It holds labels." if filled else "It is a BLANK sheet (as `sheet create` writes)."
        except (ValueError, csv.Error):
            holds = "It cannot be read as a label sheet."
        return (f"LOCKED: {self.final} already exists, so every edit is refused. {holds} "
                "If it is not your finished sheet, move it aside yourself; nothing is moved automatically.")

    def state(self):
        chips = [{**row, "done": is_done(row)} for chip, row in self.rows.items() if chip in self.images]
        return {"chips": chips, "done": self.done, "total": len(chips),
                "no_image": len(self.rows) - len(chips), "locked": self.locked, "rev": self.revision}

    def save(self, chip, op, value):
        if self.locked:
            raise ValueError(self.lock_notice())
        if chip not in self.images:
            raise ValueError("Unknown chip")
        # Back up on moving to another chip: the last cell of a chip passes through "1" on the way to 0 or ?.
        if chip != self.edited and self.done // 25 > self.backed_up:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            write_atomic(self.backups / f"{LABELLER}.working-{stamp}.csv", csv_text(self.rows.values()))
            self.backed_up += 1
        rows = {**self.rows, chip: apply(self.rows[chip], op, value)}
        write_atomic(self.working, csv_text(rows.values()))
        self.rows, self.edited = rows, chip
        return {"row": {**rows[chip], "done": is_done(rows[chip])}, "done": self.done,
                "rev": self.revision}

    def finish(self):
        unfinished = [chip for chip, row in self.rows.items() if not is_done(row)]
        if unfinished:
            return {"ok": False, "chip": unfinished[0],
                    "message": f"{len(unfinished)} chips are unfinished. First: {unfinished[0]}"}
        text = csv_text(self.rows.values())
        temporary = write_temp(self.final.parent, text)
        try:
            sheet.validate(temporary, LABELLER, self.ids)
            try:
                os.link(temporary, self.final)  # atomic, and fails rather than overwrite
            except FileExistsError:
                if self.final.read_bytes() != temporary.read_bytes():
                    return {"ok": False, "message": f"{self.final} already exists and differs. "
                            "Nothing was overwritten; move it aside yourself, then press Finish."}
        except (ValueError, csv.Error) as error:
            return {"ok": False, "message": str(error)}
        finally:
            temporary.unlink(missing_ok=True)
        digest = hashlib.sha256(self.final.read_bytes()).hexdigest()
        write_atomic(self.sha, f"{digest}  {self.final.name}\n")
        return {"ok": True, "message": f"Saved {self.final}\nSHA-256 {digest}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Refuse other host names (DNS rebinding) and other origins."""
        port = self.server.server_address[1]
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and origin in (None, *(f"http://{h}" for h in hosts))

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error": "forbidden"})
        labels = self.server.labels
        if self.path == "/":
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            with self.server.lock:
                return self.send(200, {**labels.state(), "guide": self.server.guide,
                                       "classes": CLASSES})
        match = re.fullmatch(r"/img/([^/]+)/(rgb|fc)", self.path.partition("?")[0])
        if match and match[1] in labels.images:
            return self.send(200, labels.images[match[1]][match[2]].read_bytes(), "image/png")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.send(403, {"error": "forbidden"})
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with self.server.lock:
                labels = self.server.labels
                if self.path not in ("/api/save", "/api/finish"):
                    return self.send(404, {"error": "not found"})
                if body["rev"] != labels.revision:
                    return self.send(409, {"error": "NOT SAVED: the labels changed in another tab or session."})
                result = (labels.save(body["chip"], body["op"], body["value"])
                          if self.path == "/api/save" else labels.finish())
        except (ValueError, KeyError, TypeError) as error:
            return self.send(400, {"error": str(error)})
        except OSError as error:
            return self.send(500, {"error": f"NOT SAVED: {error}"})
        self.send(200, result)


def serve(labels, port=PORT):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.labels, server.lock, server.guide = labels, threading.Lock(), read_guide()
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("share", nargs="?", type=Path, default=SHARE)
    parser.add_argument("--out", type=Path, help="default: <share>/../../v1")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--build-record", type=Path, help="default: <share>/../../../../data/india-gate/build_manifest.csv")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true", help="read-only startup check, then exit")
    args = parser.parse_args(argv)
    try:
        labels = Labels(args.share, args.out, args.manifest, args.build_record, lock=not args.check)
        read_guide()
        print(f"{len(labels.rows)} rows: {len(labels.images)} with an image pair, "
              f"{len(labels.rows) - len(labels.images)} without. Done {labels.done}/{len(labels.images)}.")
        print(f"Working file: {labels.working}\nFinal file:   {labels.final}")
        if labels.locked:
            print(labels.lock_notice())
        if args.check:
            return
        server = serve(labels, args.port)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot start: {error}\n")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Open {url}   (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
