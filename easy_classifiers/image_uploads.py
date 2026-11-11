"""Bounded multipart parsing shared by dataset and prediction uploads."""

from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser

from .image_processing import MAX_IMAGE_BYTES, MAX_REQUEST_BYTES


class ImageUploadLimit(MultiPartException):
    pass


class ImageMultipartParser(MultiPartParser):
    def on_part_begin(self):
        super().on_part_begin()
        self.image_size = 0

    def on_part_data(self, data, start, end):
        if self._current_part.file is not None:
            self.image_size += end - start
            if self.image_size > MAX_IMAGE_BYTES:
                raise ImageUploadLimit("Each image must be 5 MiB or smaller")
        super().on_part_data(data, start, end)

    async def parse(self):
        try:
            return await super().parse()
        except BaseException:
            # Also release spooled files on disconnects, cancellation, and malformed data.
            for handle in self._files_to_close_on_error:
                handle.close()
            raise


async def read_image_upload(request, max_images):
    if request.headers.get("content-encoding", "identity") != "identity":
        raise HTTPException(415, "Send an uncompressed multipart request")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Send images as multipart/form-data using the images field")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise ImageUploadLimit("Image requests must be 50 MiB or smaller")
            yield chunk

    parser = ImageMultipartParser(request.headers, bounded_stream(), max_files=max_images + 1,
                                  max_fields=2, max_part_size=1024 * 1024)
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
                if key != "images":
                    raise ValueError("Use the images field for every image file")
                content = await value.read(MAX_IMAGE_BYTES + 1)
                if not content or len(content) > MAX_IMAGE_BYTES:
                    raise HTTPException(413, "Each image must be nonempty and 5 MiB or smaller")
                images.append(content)
            elif key in {"name", "manifest"} and key not in fields:
                fields[key] = value
            else:
                raise ValueError("Unexpected or repeated multipart field")
        if not images:
            raise ValueError("Upload at least one image")
        return images, fields
    finally:
        await form.close()
