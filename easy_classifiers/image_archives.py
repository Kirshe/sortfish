"""Read labeled image ZIPs without extracting user-controlled filesystem paths."""

import csv
import io
import stat
import zipfile
import zlib
from pathlib import PurePosixPath

from .image_processing import MAX_IMAGE_BYTES, MAX_REQUEST_BYTES


MAX_MANIFEST_BYTES = 5 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 21000


def archive_path(name):
    parts = name.split("/")
    if (not name or name.startswith("/") or "\\" in name or ":" in name
            or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError("ZIP filenames must be relative paths without .. or backslashes")
    return PurePosixPath(name)


def read_image_archive(content, check_sample_limit):
    if not isinstance(content, bytes) or not content or len(content) > MAX_REQUEST_BYTES:
        raise ValueError("Choose a ZIP file of 50 MiB or smaller")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise ValueError("The ZIP contains too many files and folders")
            files, seen = {}, set()
            total = 0
            for member in members:
                path = archive_path(member.filename[:-1] if member.is_dir() else member.filename)
                name = str(path)
                if name in seen:
                    raise ValueError(f"The ZIP has a duplicate filename: {name}")
                seen.add(name)
                mode = stat.S_IFMT(member.external_attr >> 16)
                if mode not in {0, stat.S_IFREG, stat.S_IFDIR}:
                    raise ValueError("ZIP files cannot contain links or special files")
                if member.flag_bits & 1:
                    raise ValueError("Choose a ZIP without password protection")
                if member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                    raise ValueError("Choose a standard ZIP with stored or deflated files")
                total += member.file_size
                if total > MAX_REQUEST_BYTES:
                    raise ValueError("The ZIP must expand to 50 MiB or smaller")
                if member.is_dir() or path.parts[0] == "__MACOSX" or path.name == ".DS_Store":
                    continue
                files[name] = member
            csv_files = [name for name in files if name.lower().endswith(".csv")]
            if len(csv_files) != 1:
                raise ValueError("Include exactly one CSV with filename and label columns in the ZIP")
            csv_name = csv_files[0]

            def read(name, limit):
                member = files[name]
                if member.file_size > limit:
                    raise ValueError("The CSV must be 5 MiB or smaller" if name == csv_name else f"Image {name} must be 5 MiB or smaller")
                with archive.open(member) as handle:
                    value = handle.read(limit + 1)
                if len(value) > limit:
                    raise ValueError("A ZIP entry exceeds its size limit")
                return value

            text = read(csv_name, MAX_MANIFEST_BYTES).decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
            columns = reader.fieldnames or []
            label_column = "label" if "label" in columns else "class"
            if (len(columns) != len(set(columns)) or any(not name.strip() for name in columns)
                    or not {"filename", label_column}.issubset(columns)):
                raise ValueError("CSV needs unique filename and label columns (class is also accepted)")
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Every CSV row must match the header columns")
                rows.append(row)
                check_sample_limit(len(rows))
            if not rows:
                raise ValueError("The image CSV has no labeled examples")
            images, manifest, referenced = [], [], set()
            parent = PurePosixPath(csv_name).parent
            for index, row in enumerate(rows):
                if not row["filename"].strip() or not row[label_column].strip():
                    raise ValueError(f"CSV row {index + 2} needs an image filename and label")
                path = str(parent / archive_path(row["filename"].strip()))
                if path in referenced:
                    raise ValueError(f"List each image filename once in the CSV: {path}")
                referenced.add(path)
                if path not in files:
                    raise ValueError(f"Image listed in the CSV is missing from the ZIP: {path}")
                images.append(read(path, MAX_IMAGE_BYTES))
                manifest.append({"label": row[label_column], "group_id": row.get("group_id", "")})
            return images, manifest
    except (zipfile.BadZipFile, zipfile.LargeZipFile, UnicodeError, csv.Error, EOFError, OSError, RuntimeError, zlib.error) as exc:
        raise ValueError("The ZIP or CSV is corrupt or unreadable; use a ZIP with a UTF-8 CSV and image files") from exc
