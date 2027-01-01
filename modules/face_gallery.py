"""Files behind the gallery of saved faces: one picture per face, named by its file."""

import os
import re

import modules.globals
from modules import face_generator

_AUTOMATIC_NAME = re.compile(r"face_\d+")
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


def saved_faces() -> list:
    """Paths of the saved faces, newest first."""
    try:
        entries = [entry for entry in os.scandir(face_generator.OUTPUT_DIR)
                   if entry.is_file()
                   and entry.name.lower().endswith(tuple(modules.globals.IMAGE_EXTENSIONS))]
    except FileNotFoundError:
        return []
    entries.sort(key=lambda entry: entry.stat().st_mtime, reverse=True)
    return [entry.path for entry in entries]


def face_name(path: str) -> str:
    """The name given by the user, empty when there is none."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return "" if _AUTOMATIC_NAME.fullmatch(stem) else stem


def is_in_use(path: str) -> bool:
    """Whether this is the source face, however its path is written."""
    try:
        return os.path.samefile(path, modules.globals.source_path)
    except (OSError, TypeError):
        return False    # No source, or one of the files is gone


def rename_face(path: str, name: str) -> str:
    """Rename the file and return its new path. Never replaces another face."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    name = " ".join(name.split())[:80].strip(". ")
    if not name or _RESERVED.fullmatch(name):
        raise ValueError("unusable name")
    folder, extension = os.path.dirname(path), os.path.splitext(path)[1]
    new_path = os.path.join(folder, name + extension)
    number = 2
    while os.path.exists(new_path) and not os.path.samefile(new_path, path):
        new_path = os.path.join(folder, f"{name} {number}{extension}")
        number += 1
    os.rename(path, new_path)
    return new_path
