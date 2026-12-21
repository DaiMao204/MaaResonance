"""Set the Windows shell icon on the packaged MXU executable."""

import ctypes
from ctypes import wintypes
from pathlib import Path
from struct import Struct


RT_ICON = 3
RT_GROUP_ICON = 14
MXU_ICON_GROUP = 32512
LOAD_LIBRARY_AS_DATAFILE = 0x00000002

ICO_HEADER = Struct("<HHH")
ICO_ENTRY = Struct("<BBBBHHII")
GROUP_ICON_ENTRY = Struct("<BBBBHHIH")


def _win_error(operation: str, executable: Path) -> OSError:
    code = ctypes.get_last_error()
    detail = ctypes.FormatError(code).strip()
    return OSError(0, f"{operation}: {detail}", str(executable), code)


def _read_ico(path: Path):
    data = path.read_bytes()
    if len(data) < ICO_HEADER.size:
        raise ValueError(f"Invalid ICO header: {path}")

    reserved, kind, count = ICO_HEADER.unpack_from(data)
    directory_size = ICO_HEADER.size + count * ICO_ENTRY.size
    if reserved != 0 or kind != 1 or count == 0 or directory_size > len(data):
        raise ValueError(f"Invalid ICO directory: {path}")

    images = []
    for offset in range(ICO_HEADER.size, directory_size, ICO_ENTRY.size):
        *fields, image_size, image_offset = ICO_ENTRY.unpack_from(data, offset)
        image_end = image_offset + image_size
        if image_offset < directory_size or image_size == 0 or image_end > len(data):
            raise ValueError(f"Invalid ICO image extent: {path}")
        images.append(((*fields, image_size), data[image_offset:image_end]))
    return images


def _resource_locations(kernel, executable: Path, image_count: int):
    name_callback = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p, wintypes.LPARAM
    )
    language_callback = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMODULE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.WORD,
        wintypes.LPARAM,
    )
    kernel.LoadLibraryExW.argtypes = (wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD)
    kernel.LoadLibraryExW.restype = wintypes.HMODULE
    kernel.FreeLibrary.argtypes = (wintypes.HMODULE,)
    kernel.FreeLibrary.restype = wintypes.BOOL
    kernel.EnumResourceNamesW.argtypes = (
        wintypes.HMODULE, ctypes.c_void_p, name_callback, wintypes.LPARAM
    )
    kernel.EnumResourceNamesW.restype = wintypes.BOOL
    kernel.EnumResourceLanguagesW.argtypes = (
        wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p, language_callback, wintypes.LPARAM
    )
    kernel.EnumResourceLanguagesW.restype = wintypes.BOOL

    occupied_ids = set()
    languages = []

    @name_callback
    def collect_id(_module, _type, name, _context):
        # IS_INTRESOURCE encodes numeric resource names in the low 16 bits.
        if name and name <= 0xFFFF:
            occupied_ids.add(name)
        return True

    @language_callback
    def collect_language(_module, _type, _name, language, _context):
        languages.append(language)
        return True

    module = kernel.LoadLibraryExW(str(executable), None, LOAD_LIBRARY_AS_DATAFILE)
    if not module:
        raise _win_error("Open PE resources", executable)
    try:
        if not kernel.EnumResourceNamesW(module, RT_ICON, collect_id, 0):
            raise _win_error("Read PE icon image IDs", executable)
        if not kernel.EnumResourceLanguagesW(
            module, RT_GROUP_ICON, MXU_ICON_GROUP, collect_language, 0
        ):
            raise _win_error(f"Read MXU icon group {MXU_ICON_GROUP}", executable)
    finally:
        kernel.FreeLibrary(module)

    # Leave any images referenced by other icon groups intact.
    image_ids = [number for number in range(1, 0x10000) if number not in occupied_ids]
    if len(image_ids) < image_count:
        raise ValueError(f"Not enough available PE icon resource IDs: {executable}")
    return image_ids[:image_count], languages


def replace_executable_icon(executable: Path, icon: Path) -> None:
    """Replace MXU's default icon group on a Windows release copy."""
    images = _read_ico(icon)
    executable = executable.resolve(strict=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    image_ids, languages = _resource_locations(kernel, executable, len(images))

    group = ICO_HEADER.pack(0, 1, len(images)) + b"".join(
        GROUP_ICON_ENTRY.pack(*fields, image_id)
        for image_id, (fields, _) in zip(image_ids, images)
    )
    kernel.BeginUpdateResourceW.argtypes = (wintypes.LPCWSTR, wintypes.BOOL)
    kernel.BeginUpdateResourceW.restype = wintypes.HANDLE
    kernel.UpdateResourceW.argtypes = (
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.WORD,
        ctypes.c_char_p,
        wintypes.DWORD,
    )
    kernel.UpdateResourceW.restype = wintypes.BOOL
    kernel.EndUpdateResourceW.argtypes = (wintypes.HANDLE, wintypes.BOOL)
    kernel.EndUpdateResourceW.restype = wintypes.BOOL

    update = kernel.BeginUpdateResourceW(str(executable), False)
    if not update:
        raise _win_error("Open PE resources for update", executable)
    try:
        for language in languages:
            for image_id, (_, data) in zip(image_ids, images):
                if not kernel.UpdateResourceW(
                    update, RT_ICON, image_id, language, data, len(data)
                ):
                    raise _win_error(f"Replace PE icon image {image_id}", executable)
            if not kernel.UpdateResourceW(
                update, RT_GROUP_ICON, MXU_ICON_GROUP, language, group, len(group)
            ):
                raise _win_error(f"Replace MXU icon group {MXU_ICON_GROUP}", executable)
    except BaseException:
        kernel.EndUpdateResourceW(update, True)
        raise

    if not kernel.EndUpdateResourceW(update, False):
        raise _win_error("Save PE icon resources", executable)
