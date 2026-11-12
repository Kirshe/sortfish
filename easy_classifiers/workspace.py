"""Persistent datasets and training runs for the local web application."""

import csv
import hashlib
import io
import json
import secrets
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .data import describe, load_examples, split_groups
from .plans import DatasetLimitError, get_plan
from .image_data import load_image_examples
from .image_processing import image_digest
from .example_catalog import EXAMPLES, ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


class Workspace:
    def __init__(self, directory, plan=None):
        self.plan = get_plan(plan)
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "workspace.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, filename TEXT NOT NULL,
                    created_at TEXT NOT NULL, columns_json TEXT NOT NULL, summary_json TEXT
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, name TEXT NOT NULL,
                    status TEXT NOT NULL, phase TEXT NOT NULL, progress INTEGER NOT NULL,
                    settings_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    error TEXT, result_json TEXT
                );
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY, model_id TEXT NOT NULL, name TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE, prefix TEXT NOT NULL,
                    created_at TEXT NOT NULL, revoked_at TEXT, last_used_at TEXT,
                    request_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS api_usage (
                    key_id TEXT NOT NULL, minute INTEGER NOT NULL, count INTEGER NOT NULL,
                    PRIMARY KEY (key_id, minute)
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspace_settings (
                    name TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS resource_owners (
                    kind TEXT NOT NULL, resource_id TEXT NOT NULL, user_id TEXT NOT NULL,
                    PRIMARY KEY (kind, resource_id)
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(datasets)")}
            if "input_type" not in columns:
                db.execute("ALTER TABLE datasets ADD COLUMN input_type TEXT NOT NULL DEFAULT 'text'")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def dataset_folder(self, dataset_id):
        self.dataset(dataset_id)
        return self.directory / "datasets" / dataset_id

    def run_folder(self, run_id):
        self.run(run_id)
        return self.directory / "runs" / run_id

    def dataset(self, dataset_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        if row is None:
            raise KeyError("Dataset not found")
        result = dict(row)
        result["columns"] = json.loads(result.pop("columns_json"))
        result["summary"] = json.loads(result.pop("summary_json") or "null")
        if result["input_type"] == "image":
            manifest = json.loads((self.directory / "datasets" / dataset_id / "data.json").read_text())
            result["preview"] = [{"id": row["id"], "label": row["label"], "group_id": row["group_id"],
                                  "url": f"/api/datasets/{dataset_id}/images/{row['id']}"} for row in manifest]
            return result
        path = self.directory / "datasets" / dataset_id / "raw.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            result["preview"] = list(csv.DictReader(handle))[:8]
        return result

    def upload(self, name, filename, content):
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Choose a CSV containing text and labels")
        if len(content.encode("utf-8")) > 5 * 1024 * 1024:
            raise ValueError("CSV files must be 5 MB or smaller")
        reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
        columns = reader.fieldnames
        if not columns or len(columns) != len(set(columns)) or any(not column.strip() for column in columns):
            raise ValueError("CSV needs a header row with unique, nonempty column names")
        rows = list(reader)
        if not rows or len(rows) > 20000:
            raise ValueError("Choose a CSV with between 1 and 20,000 examples")
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError("Every CSV row must have the same number of columns as the header")
        self.check_sample_limit(len(rows))
        dataset_id = uuid.uuid4().hex
        folder = self.directory / "datasets" / dataset_id
        folder.mkdir(parents=True)
        (folder / "raw.csv").write_text(content.lstrip("\ufeff"), encoding="utf-8")
        with self.connect() as db:
            db.execute("INSERT INTO datasets (id,name,filename,created_at,columns_json,summary_json) VALUES (?,?,?,?,?,NULL)",
                       (dataset_id, name.strip() or Path(filename).stem, Path(filename).name, now(), json.dumps(columns)))
        return self.dataset(dataset_id)

    def check_sample_limit(self, samples):
        if samples > self.plan["sample_limit"]:
            raise DatasetLimitError(self.plan, samples)

    def upload_text_examples(self, name, examples):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Give this classifier a name")
        if not isinstance(examples, list) or not examples:
            raise ValueError("Add labeled text samples before validating")
        self.check_sample_limit(len(examples))
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=["id", "text", "label", "group_id"])
        writer.writeheader()
        for index, example in enumerate(examples):
            if (not isinstance(example, dict) or any(not isinstance(example.get(field), str) or not example[field].strip()
                                                     for field in ("text", "label"))):
                raise ValueError(f"Sample {index + 1} needs text and a label")
            group = example.get("group_id", "")
            if not isinstance(group, str):
                raise ValueError("Related-sample groups must be text")
            writer.writerow({"id": f"sample-{index + 1}", "text": example["text"], "label": example["label"],
                             "group_id": group.strip() or hashlib.sha256(example["text"].strip().encode("utf-8")).hexdigest()})
        dataset = self.upload(name, "manual-examples.csv", buffer.getvalue())
        try:
            return self.validate(dataset["id"], {field: field for field in writer.fieldnames})
        except Exception:
            with self.connect() as db:
                db.execute("DELETE FROM datasets WHERE id=?", (dataset["id"],))
            shutil.rmtree(self.directory / "datasets" / dataset["id"])
            raise

    def upload_image_archive(self, name, content):
        from .image_archives import read_image_archive

        images, manifest = read_image_archive(content, self.check_sample_limit)
        return self.upload_images(name, images, manifest)

    def load_example(self, example_id):
        if example_id not in EXAMPLES:
            raise KeyError("Example not found")
        example = EXAMPLES[example_id]
        path = example["path"]
        if example["input_type"] == "image":
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.check_sample_limit(len(rows))
            return self.upload_images(example["name"],
                                      [(path.parent / row["filename"]).read_bytes() for row in rows], rows)
        dataset = self.upload(example["name"], path.name, path.read_text(encoding="utf-8"))
        mapping = {key: key for key in ["text", "label", "id", "group_id"] if key in dataset["columns"]}
        return self.validate(dataset["id"], mapping)

    def upload_images(self, name, images, manifest):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Give this image classifier a name")
        if not images or not isinstance(manifest, list) or len(manifest) != len(images):
            raise ValueError("Provide a label entry for each uploaded image")
        self.check_sample_limit(len(images))
        dataset_id = uuid.uuid4().hex
        folder = self.directory / "datasets" / dataset_id
        folder.mkdir(parents=True)
        try:
            (folder / "images").mkdir()
            rows, duplicates = [], {}
            for index, (content, entry) in enumerate(zip(images, manifest)):
                if not isinstance(entry, dict) or not isinstance(entry.get("label"), str) or not entry["label"].strip():
                    raise ValueError(f"Choose a label for image {index + 1}")
                label = entry["label"].strip()
                group = entry.get("group_id", "")
                if len(label) > 200 or not isinstance(group, str) or len(group) > 200:
                    raise ValueError("Labels and related-image groups must be 200 characters or fewer")
                digest = image_digest(content)
                supplied = group.strip()
                if digest in duplicates:
                    previous_label, previous_group, previous_supplied = duplicates[digest]
                    if previous_label != label:
                        raise ValueError("Duplicate images have conflicting labels")
                    if supplied != previous_supplied:
                        raise ValueError("Duplicate images must share the same related-image group")
                    group = previous_group
                else:
                    group = f"user:{supplied}" if supplied else f"content:{digest}"
                    duplicates[digest] = (label, group, supplied)
                example_id = f"image-{index + 1}"
                relative = f"images/{example_id}"
                (folder / relative).write_bytes(content)
                rows.append({"id": example_id, "image": relative, "label": label,
                             "group_id": group, "image_sha256": digest})
            (folder / "data.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            validated = load_image_examples(folder / "data.json")
            train, test = split_groups(validated)
            summary = {**describe(validated), "labels": sorted({row["label"] for row in validated}),
                       "train_messages": len(train), "test_messages": len(test), "mapping": {}}
            with self.connect() as db:
                db.execute("INSERT INTO datasets (id,name,filename,created_at,columns_json,summary_json,input_type) VALUES (?,?,?,?,?,?,?)",
                           (dataset_id, name.strip()[:120], f"{len(rows)} images", now(), "[]", json.dumps(summary), "image"))
        except Exception:
            shutil.rmtree(folder)
            raise
        return self.dataset(dataset_id)

    def image_path(self, owner_id, image_id, run=False):
        folder = self.run_folder(owner_id) if run else self.dataset_folder(owner_id)
        path = folder / "data.json"
        if not path.is_file():
            raise KeyError("Image not found")
        rows = json.loads(path.read_text())
        row = next((item for item in rows if item["id"] == image_id), None)
        if row is None:
            raise KeyError("Image not found")
        location = (folder / row["image"]).resolve()
        if not location.is_relative_to(folder.resolve()):
            raise KeyError("Image not found")
        return location

    def validate(self, dataset_id, mapping):
        dataset = self.dataset(dataset_id)
        if dataset["input_type"] == "image":
            rows = load_image_examples(self.dataset_folder(dataset_id) / "data.json")
            self.check_sample_limit(len(rows))
            split_groups(rows)
            return dataset
        selected = {key: mapping.get(key) or None for key in ["text", "label", "group_id", "id"]}
        if any(value is not None and not isinstance(value, str) for value in selected.values()):
            raise ValueError("Column mappings must be column names")
        if not selected["text"] or not selected["label"]:
            raise ValueError("Select the text and label columns")
        chosen = [value for value in selected.values() if value]
        if len(chosen) != len(set(chosen)) or not set(chosen).issubset(dataset["columns"]):
            raise ValueError("Choose a different existing CSV column for each field")
        folder = self.dataset_folder(dataset_id)
        with (folder / "raw.csv").open(encoding="utf-8", newline="") as handle:
            raw = list(csv.DictReader(handle))
        self.check_sample_limit(len(raw))
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=[key for key, column in selected.items() if column])
        writer.writeheader()
        writer.writerows({key: row[column] for key, column in selected.items() if column} for row in raw)
        candidate = folder / "candidate.csv"
        candidate.write_text(buffer.getvalue(), encoding="utf-8")
        try:
            rows = load_examples(candidate)
            train, test = split_groups(rows)
        finally:
            candidate.unlink(missing_ok=True)
        summary = {**describe(rows), "labels": sorted({row["label"] for row in rows}), "mapping": selected,
                   "train_messages": len(train), "test_messages": len(test)}
        # Write normalized rows, including generated identities, for the worker.
        with (folder / "data.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", "group_id"])
            writer.writeheader()
            writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
        with self.connect() as db:
            db.execute("UPDATE datasets SET summary_json=? WHERE id=?", (json.dumps(summary), dataset_id))
        return self.dataset(dataset_id)

    def create_run(self, dataset_id, settings):
        dataset = self.dataset(dataset_id)
        name = settings.get("name", dataset["name"])
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Give this classifier a name")
        if dataset["summary"] is None:
            raise ValueError("Validate the dataset before starting training")
        image_input = dataset["input_type"] == "image"
        dataset_folder = self.dataset_folder(dataset_id)
        self.check_sample_limit(len(load_image_examples(dataset_folder / "data.json") if image_input else load_examples(dataset_folder / "data.csv")))
        if "features" in settings and (image_input or settings["features"] != "modernbert"):
            raise ValueError("Training method is selected automatically; remove the features setting")
        if not isinstance(settings.get("offline", False), bool):
            raise ValueError("Offline mode must be true or false")
        seed = settings.get("seed", 42)
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Seed must be an integer between 0 and 4294967295")
        settings = {"features": "dinov2" if image_input else "modernbert", "input_type": dataset["input_type"],
                    "offline": settings.get("offline", False), "seed": seed}
        run_id = uuid.uuid4().hex
        folder = self.directory / "runs" / run_id
        folder.mkdir(parents=True)
        if image_input:
            shutil.copytree(dataset_folder / "images", folder / "images")
            shutil.copyfile(dataset_folder / "data.json", folder / "data.json")
        else:
            content = (dataset_folder / "data.csv").read_bytes()
            (folder / "data.csv").write_bytes(content)
        timestamp = now()
        with self.connect() as db:
            db.execute("INSERT INTO runs VALUES (?,?,?,'queued','queued',0,?,?,?,NULL,NULL)",
                       (run_id, dataset_id, name.strip()[:120], json.dumps(settings), timestamp, timestamp))
        return self.run(run_id)

    @staticmethod
    def decode_run(row):
        result = dict(row)
        result["settings"] = json.loads(result.pop("settings_json"))
        result["result"] = json.loads(result.pop("result_json") or "null")
        return result

    def run(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError("Training run not found")
        return self.decode_run(row)

    def runs(self, owner_id=None):
        with self.connect() as db:
            query = "SELECT * FROM runs"
            if owner_id is not None:
                query += " WHERE dataset_id IN (SELECT resource_id FROM resource_owners WHERE kind='dataset' AND user_id=?)"
            return [self.decode_run(row) for row in db.execute(query + " ORDER BY created_at DESC", (owner_id,) if owner_id is not None else ())
                    if json.loads(row["settings_json"]).get("features") != "tfidf"]

    def create_key(self, model_id, name):
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("Give the key a name of up to 80 characters")
        secret = "ec_" + secrets.token_urlsafe(32)
        key_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO api_keys (id,model_id,name,key_hash,prefix,created_at) VALUES (?,?,?,?,?,?)",
                       (key_id, model_id, name.strip(), self.secret_hash(secret), secret[:11], now()))
        return {**next(key for key in self.keys(model_id) if key["id"] == key_id), "key": secret}

    @staticmethod
    def secret_hash(secret):
        return hashlib.sha256(secret.encode()).hexdigest()

    def keys(self, model_id):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,model_id,name,prefix,created_at,revoked_at,last_used_at,request_count "
                "FROM api_keys WHERE model_id=? ORDER BY created_at DESC", (model_id,))]

    def revoke_key(self, model_id, key_id):
        with self.connect() as db:
            result = db.execute("UPDATE api_keys SET revoked_at=COALESCE(revoked_at,?) WHERE id=? AND model_id=?",
                                (now(), key_id, model_id))
            if not result.rowcount:
                raise KeyError("API key not found")

    def consume_key(self, secret, model_id=None, limit=60):
        """Authenticate, scope, and rate-limit atomically across server processes."""
        minute = int(time.time()) // 60
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM api_keys WHERE key_hash=? AND revoked_at IS NULL",
                             (self.secret_hash(secret),)).fetchone()
            if row is None:
                return "unauthorized", None
            if model_id is not None and row["model_id"] != model_id:
                return "forbidden", None
            usage = db.execute("SELECT count FROM api_usage WHERE key_id=? AND minute=?", (row["id"], minute)).fetchone()
            if usage and usage["count"] >= limit:
                return "rate_limited", None
            db.execute("INSERT INTO api_usage VALUES (?,?,1) ON CONFLICT(key_id,minute) DO UPDATE SET count=count+1",
                       (row["id"], minute))
            db.execute("UPDATE api_keys SET request_count=request_count+1,last_used_at=? WHERE id=?", (now(), row["id"]))
            db.execute("DELETE FROM api_usage WHERE minute < ?", (minute - 2,))
        return "ok", row["model_id"]

    def create_session(self):
        token = secrets.token_urlsafe(32)
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (int(time.time()),))
            db.execute("INSERT INTO sessions VALUES (?,?)", (self.secret_hash(token), int(time.time()) + 43200))
        return token

    def configure_auth(self, secret):
        """Rotating the workspace token also invalidates existing sessions."""
        fingerprint = self.secret_hash(secret)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT value FROM workspace_settings WHERE name='auth_fingerprint'").fetchone()
            if row is None or row["value"] != fingerprint:
                db.execute("DELETE FROM sessions")
            db.execute("INSERT INTO workspace_settings VALUES ('auth_fingerprint',?) "
                       "ON CONFLICT(name) DO UPDATE SET value=excluded.value", (fingerprint,))

    def valid_session(self, token):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM sessions WHERE token_hash=? AND expires_at>?",
                              (self.secret_hash(token), int(time.time()))).fetchone() is not None

    def revoke_session(self, token):
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (self.secret_hash(token),))

    def update_run(self, run_id, **fields):
        allowed = {"status", "phase", "progress", "error", "result_json"}
        if not fields or not set(fields).issubset(allowed):
            raise ValueError("Unsupported run update")
        fields["updated_at"] = now()
        with self.connect() as db:
            db.execute("UPDATE runs SET " + ",".join(f"{key}=?" for key in fields) + " WHERE id=?",
                       (*fields.values(), run_id))

    def claim_run(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM runs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if row:
                db.execute("UPDATE runs SET status='running',phase='loading',progress=5,updated_at=? WHERE id=?",
                           (now(), row["id"]))
        return self.run(row["id"]) if row else None

    def recover_interrupted(self):
        with self.connect() as db:
            db.execute("UPDATE runs SET status='failed',phase='interrupted',error=?,updated_at=? WHERE status='running'",
                       ("Training was interrupted when the server stopped. Start a new run to retry; cached embeddings can be reused.", now()))
