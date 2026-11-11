"""Bounded multipart parsing shared by dataset and prediction uploads."""

from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser

from .image_processing import MAX_IMAGE_BYTES, MAX_REQUEST_BYTES


class ImageUploadLimit(MultiPartException):
    pass


class ImageMultipartParser(MultiPartParser):
    def __init__(self, *args, file_limit=None, archive=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.file_limit = MAX_IMAGE_BYTES if file_limit is None else file_limit
        self.archive = archive

    def on_part_begin(self):
        super().on_part_begin()
        self.image_size = 0

    def on_part_data(self, data, start, end):
        if self._current_part.file is not None:
            self.image_size += end - start
            if self.image_size > self.file_limit:
                raise ImageUploadLimit("ZIP files must be 50 MiB or smaller" if self.archive else "Each image must be 5 MiB or smaller")
        super().on_part_data(data, start, end)

    async def parse(self):
        try:
            return await super().parse()
        except BaseException:
            # Also release spooled files on disconnects, cancellation, and malformed data.
            for handle in self._files_to_close_on_error:
                handle.close()
            raise


async def read_image_upload(request, max_images, archive=False):
    file_field = "archive" if archive else "images"
    file_limit = MAX_REQUEST_BYTES if archive else MAX_IMAGE_BYTES
    if request.headers.get("content-encoding", "identity") != "identity":
        raise HTTPException(415, "Send an uncompressed multipart request")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, f"Send multipart/form-data using the {file_field} field")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise ImageUploadLimit("Image requests must be 50 MiB or smaller")
            yield chunk

    parser = ImageMultipartParser(request.headers, bounded_stream(), max_files=max_images + 1,
                                  max_fields=2, max_part_size=1024 * 1024, file_limit=file_limit, archive=archive)
    try:
        form = await parser.parse()
    except ImageUploadLimit as exc:
        raise HTTPException(413, exc.message) from exc
    except (MultiPartException, MultipartParseError) as exc:
        if "Too many files" in str(getattr(exc, "message", exc)):
            raise ValueError(f"Upload at most {max_images} images") from exc
        raise ValueError("Invalid multipart upload: " + str(getattr(exc, "message", exc))) from exc
    try:
        images, fields = [], {}
        for key, value in form.multi_items():
            if isinstance(value, UploadFile):
                if key != file_field:
                    raise ValueError(f"Use the {file_field} field for the uploaded file")
                content = await value.read(file_limit + 1)
                if not content or len(content) > file_limit:
                    raise HTTPException(413, "Choose a nonempty ZIP of 50 MiB or smaller" if archive else "Each image must be nonempty and 5 MiB or smaller")
                images.append(content)
            elif key in ({"name"} if archive else {"name", "manifest"}) and key not in fields:
                fields[key] = value
            else:
                raise ValueError("Unexpected or repeated multipart field")
        if not images:
            raise ValueError("Choose a ZIP file" if archive else "Upload at least one image")
        if archive and len(images) != 1:
            raise ValueError("Upload exactly one ZIP file")
        return images, fields
    finally:
        await form.close()
