"""Scheduling for the thread that converts audio."""

import sys


def _no_op():
    return None


def boost_audio_thread():
    """Windows: register the calling thread with MMCSS as "Pro Audio", the class PortAudio gives its own WASAPI
    and ASIO threads, so a busy system (a game, OBS) delays the conversion no more than it would delay the audio
    callbacks. Returns a function that undoes it. Does nothing elsewhere, or when Windows refuses."""
    if sys.platform != "win32":
        return _no_op
    try:
        import ctypes
        from ctypes import wintypes

        avrt = ctypes.WinDLL("avrt")
        avrt.AvSetMmThreadCharacteristicsW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD))
        avrt.AvSetMmThreadCharacteristicsW.restype = wintypes.HANDLE
        avrt.AvRevertMmThreadCharacteristics.argtypes = (wintypes.HANDLE,)
        avrt.AvRevertMmThreadCharacteristics.restype = wintypes.BOOL
        task_index = wintypes.DWORD(0)
        handle = avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ctypes.byref(task_index))
    except (AttributeError, OSError):
        return _no_op
    if not handle:
        return _no_op
    return lambda: avrt.AvRevertMmThreadCharacteristics(handle)
