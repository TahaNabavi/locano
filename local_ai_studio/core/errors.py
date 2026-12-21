"""Typed application errors with user-facing messages."""

from __future__ import annotations


class AppError(Exception):
    """Base class for errors that are safe to show to the user."""


class ModelFileError(AppError):
    pass


class BackendError(AppError):
    pass


class BackendNotConfiguredError(BackendError):
    pass


class UnsupportedFlagError(BackendError):
    pass


class PortInUseError(BackendError):
    pass


class ServerStartError(BackendError):
    pass


class InferenceError(AppError):
    pass


class HuggingFaceError(AppError):
    pass


class DownloadError(AppError):
    pass
