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
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def archive_path(name):
    parts = name.split("/")
    if (not name or name.startswith("/") or "\\" in name or ":" in name
            or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError("ZIP filenames must be relative paths without .. or backslashes")
    return PurePosixPath(name)


def _folder_manifest(files, check_sample_limit):
    if not files:
        raise ValueError("Add images to one folder per label in the ZIP")
    check_sample_limit(len(files))
    paths = sorted(files)
    first = paths[0].parts
    root_depth = 1 if len(first) == 3 else 0
    root = first[:root_depth]
    label_folders, manifest = {}, []
    for path in paths:
        if len(path.parts) != root_depth + 2 or path.parts[:root_depth] != root:
            raise ValueError("Put images directly in one folder per label, at the ZIP root or inside one common folder")
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Use JPEG, PNG, or static WebP files in label folders: {path}")
        folder = path.parts[root_depth]
        label = folder.strip()
        if not label or label_folders.setdefault(label, folder) != folder:
            raise ValueError("Label folders must have distinct, non-blank names after trimming spaces")
        manifest.append({"label": label})
    return paths, manifest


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
                if path in seen:
                    raise ValueError(f"The ZIP has a duplicate filename: {path}")
                seen.add(path)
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
                files[path] = member

            def read(path, limit, description=None):
                member = files[path]
                if member.file_size > limit:
                    raise ValueError(f"{description or f'Image {path}'} must be 5 MiB or smaller")
                with archive.open(member) as handle:
                    value = handle.read(limit + 1)
                if len(value) > limit:
                    raise ValueError("A ZIP entry exceeds its size limit")
                return value

            csv_files = [path for path in files if path.name.lower().endswith(".csv")]
            if not csv_files:
                paths, manifest = _folder_manifest(files, check_sample_limit)
                return [read(path, MAX_IMAGE_BYTES) for path in paths], manifest
            if len(csv_files) != 1:
                raise ValueError("Include only one CSV with filename and label columns in the ZIP")
            csv_name, = csv_files
            text = read(csv_name, MAX_MANIFEST_BYTES, "The CSV").decode("utf-8-sig")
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
            parent = csv_name.parent
            for index, row in enumerate(rows):
                if not row["filename"].strip() or not row[label_column].strip():
                    raise ValueError(f"CSV row {index + 2} needs an image filename and label")
                path = parent / archive_path(row["filename"].strip())
                if path in referenced:
                    raise ValueError(f"List each image filename once in the CSV: {path}")
                referenced.add(path)
                if path not in files:
                    raise ValueError(f"Image listed in the CSV is missing from the ZIP: {path}")
                images.append(read(path, MAX_IMAGE_BYTES))
                manifest.append({"label": row[label_column], "group_id": row.get("group_id", "")})
            return images, manifest
    except (zipfile.BadZipFile, zipfile.LargeZipFile, UnicodeError, csv.Error, EOFError, OSError, RuntimeError, zlib.error) as exc:
        raise ValueError("The ZIP or CSV is corrupt or unreadable; use a ZIP with label folders or a UTF-8 label CSV") from exc
