"""Shared helper for validating and saving uploaded files safely."""
import os
import uuid

from flask import current_app

IMAGE_EXT = {"jpg", "jpeg", "png"}
VIDEO_EXT = {"mp4", "avi", "mov", "mkv"}

MAX_IMAGE_BYTES = 15 * 1024 * 1024   # 15 MB per image
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB per video


def get_file_ext(file):
    if not file or not file.filename or "." not in file.filename:
        return ""
    return file.filename.rsplit(".", 1)[-1].lower()


def get_stream_size(file):
    """Determine uploaded file size in bytes without consuming the stream."""
    stream = file.stream
    pos = stream.tell()
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(pos)
    return size


def validate_upload(file, allowed_ext):
    """Validate extension and file size. Returns (ext, error_message_or_None)."""
    if not file or not file.filename:
        return None, "No file selected."
    ext = get_file_ext(file)
    if ext not in allowed_ext:
        return None, f"Unsupported file type for '{file.filename}'."
    size = get_stream_size(file)
    if size <= 0:
        return None, f"Uploaded file '{file.filename}' is empty."
    limit = MAX_IMAGE_BYTES if ext in IMAGE_EXT else MAX_VIDEO_BYTES
    if size > limit:
        limit_mb = limit // (1024 * 1024)
        return None, f"File '{file.filename}' exceeds the {limit_mb} MB limit."
    return ext, None


def save_upload(file, allowed_ext):
    """Save under a random name. Returns (filename, ext), or None if missing/invalid."""
    ext, err = validate_upload(file, allowed_ext)
    if err:
        return None
    name = f"{uuid.uuid4().hex}.{ext}"
    file.save(os.path.join(current_app.config["UPLOAD_DIR"], name))
    return name, ext
