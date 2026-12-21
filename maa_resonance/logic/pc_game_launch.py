"""Find the Windows client shortcut and submit it to the shell without changing its launch settings."""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
import os
from pathlib import Path
import re
import sys
from uuid import UUID


class PcGameLaunchError(RuntimeError):
    """The PC game shortcut could not be found, validated, or opened."""


_GAME_LINK = "雷索纳斯.lnk"
_GAME_EXECUTABLES = {"雷索纳斯.exe", "resonance.exe"}
_APPS_FOLDER_PREFIXES = ("shell:appsfolder\\", "::{4234d49b-0245-4df3-b780-3893943456e1}\\")
_UNINSTALL_FLAG = re.compile(r'(?:^|[\s"])[/-]{1,2}(?:uninstall|uninst|remove|update-only)(?=$|[\s"=:])', re.I)


def _search_folders():
    # These Shell folder IDs follow redirected user folders as well as the shared ones.
    shell = ctypes.windll.shell32
    for csidl, recursive in ((0x10, False), (0x19, False), (0x02, True), (0x17, True)):
        path = ctypes.create_unicode_buffer(260)
        if shell.SHGetFolderPathW(None, csidl, None, 0, path) == 0 and path.value:
            yield Path(path.value), recursive


@contextmanager
def _shell_apartment():
    ole = ctypes.windll.ole32
    init_result = ole.CoInitializeEx(None, 2)
    # RPC_E_CHANGED_MODE means this thread already has a different usable apartment.
    if init_result < 0 and init_result != -2147417850:
        raise PcGameLaunchError("无法初始化 Windows 快捷方式服务。")
    try:
        yield
    finally:
        if init_result >= 0:
            ole.CoUninitialize()


@_shell_apartment()
def _shortcut_properties(path: Path) -> tuple[str, str, str]:
    # SHCreateItemFromParsingName + IShellItem2::GetString reads Shell properties
    # without resolving/moving the link or starting its target.
    ole, shell, props = ctypes.windll.ole32, ctypes.windll.shell32, ctypes.windll.propsys
    ptr = ctypes.c_void_p
    item = ptr()
    iid = ctypes.create_string_buffer(UUID("7e9fb0d3-919f-4307-ab2e-9b1860310c93").bytes_le, 16)
    try:
        if shell.SHCreateItemFromParsingName(str(path), None, ctypes.byref(iid), ctypes.byref(item)) < 0:
            raise PcGameLaunchError(f"Windows 无法读取快捷方式：{path}")
        get_string = ctypes.WINFUNCTYPE(ctypes.c_long, ptr, ctypes.POINTER(ptr))(17, "IShellItem2::GetString")
        values = []
        for name in ("System.Link.TargetParsingPath", "System.Link.Arguments", "System.AppUserModel.ID"):
            key = ctypes.create_string_buffer(20)  # PROPERTYKEY: GUID + DWORD
            value = ptr()
            if props.PSGetPropertyKeyFromName(name, ctypes.byref(key)) < 0:
                raise PcGameLaunchError(f"Windows 无法读取快捷方式属性 {name}。")
            try:
                hr = get_string(item, ctypes.byref(key), ctypes.byref(value))
                values.append(ctypes.wstring_at(value) if hr >= 0 and value.value else "")
            finally:
                if value.value:
                    ole.CoTaskMemFree(value)
        return values[0], values[1], values[2]
    finally:
        if item.value:
            ctypes.WINFUNCTYPE(ctypes.c_ulong)(2, "IUnknown::Release")(item)


@_shell_apartment()
def _installed_shell_app(app_id: str) -> bool:
    if not app_id or "\\" in app_id or "/" in app_id:
        return False
    item = ctypes.c_void_p()
    try:
        hr = ctypes.windll.shell32.SHParseDisplayName(
            "shell:AppsFolder\\" + app_id, None, ctypes.byref(item), 0, None
        )
        return hr >= 0 and bool(item.value)
    finally:
        if item.value:
            ctypes.windll.ole32.CoTaskMemFree(item)


def _is_maintenance_name(stem: str) -> bool:
    name = stem.casefold()
    return any(word in name for word in ("卸载", "卸載", "卸除", "更新器", "更新程序", "uninstall")) or (
        name.endswith("updater") or re.fullmatch(r"unins(?:t)?\d*|(?:auto)?update|updatehelper", name) is not None
    )


def _validate_shortcut(path: Path, *, automatic: bool) -> None:
    if not path.is_absolute() or path.suffix.casefold() != ".lnk" or not path.is_file():
        raise PcGameLaunchError(f"请选择已存在的 Windows .lnk 快捷方式绝对路径：{path}")
    try:
        target, arguments, app_id = _shortcut_properties(path)
    except OSError as exc:
        raise PcGameLaunchError(f"Windows 无法读取快捷方式：{path}。{exc}") from exc
    exe = Path(os.path.expandvars(target)) if target else None
    if _is_maintenance_name(path.stem) or (exe and _is_maintenance_name(exe.stem)) or _UNINSTALL_FLAG.search(arguments):
        raise PcGameLaunchError(f"该快捷方式用于卸载或更新，无法用来启动游戏：{path}")
    if exe and exe.name.casefold() == "msiexec.exe" and re.search(r"(?:^|\s)[/-]x(?=$|[\s{\"'])", arguments, re.I):
        raise PcGameLaunchError(f"该快捷方式用于卸载，无法用来启动游戏：{path}")
    if not automatic and (target.casefold().startswith(_APPS_FOLDER_PREFIXES) or (not target and app_id)):
        # A Shell application can have no filesystem target, or have since been uninstalled.
        shell_id = target.split("\\", 1)[1] if target else app_id
        if _installed_shell_app(shell_id):
            return
        raise PcGameLaunchError(f"快捷方式指定的 Windows 应用已经失效：{path}")
    if not exe or not exe.is_absolute() or exe.suffix.casefold() != ".exe" or not exe.is_file():
        raise PcGameLaunchError(f"快捷方式缺少可用的应用目标：{path}")
    if automatic and exe.name.casefold() not in _GAME_EXECUTABLES:
        raise PcGameLaunchError(f"快捷方式指向其他程序：{path}")


def find_game_shortcut(configured_path: str = "") -> Path:
    """Return a verified shortcut. An explicit selection takes precedence over automatic discovery."""
    if sys.platform != "win32":
        raise PcGameLaunchError("PC 客户端快捷方式只能在 Windows 上使用。")
    configured = str(configured_path or "").strip()
    if configured:
        if configured.startswith('"') and configured.endswith('"'):
            configured = configured[1:-1]
        path = Path(os.path.expandvars(configured)).expanduser()
        _validate_shortcut(path, automatic=False)
        return path
    for folder, recursive in _search_folders():
        candidates = sorted(folder.rglob(_GAME_LINK)) if recursive else (folder / _GAME_LINK,)
        for path in candidates:
            if path.is_file():
                try:
                    _validate_shortcut(path, automatic=True)
                    return path
                except PcGameLaunchError:
                    continue
    raise PcGameLaunchError("未在个人或公共桌面、开始菜单找到可用的「雷索纳斯.lnk」，请手动指定游戏快捷方式。")


def start_game_shortcut(shortcut: Path) -> None:
    """Submit the original link, preserving its arguments and working directory. Window readiness is checked by the caller."""
    if sys.platform != "win32":
        raise PcGameLaunchError("PC 客户端快捷方式只能在 Windows 上使用。")
    try:
        _validate_shortcut(shortcut, automatic=False)
        os.startfile(str(shortcut))
    except OSError as exc:
        raise PcGameLaunchError(f"Windows 无法打开游戏快捷方式：{shortcut}。{exc}") from exc
