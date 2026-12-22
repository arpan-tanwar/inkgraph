"""Exceptions raised for user-facing failures. The CLI prints them without a traceback."""


class InkgraphError(Exception):
    """Base class of every expected failure."""


class PlanError(InkgraphError):
    """An `inkplan` is malformed, or a graph file could not be turned into one."""


class ShaderError(InkgraphError):
    """A kernel is unknown, its source is missing, or it does not compile."""


class RenderError(InkgraphError):
    """A plan cannot be executed with the given resources or options."""


class GLContextError(RenderError):
    """No usable OpenGL 3.3 core context could be created."""


class VideoError(InkgraphError):
    """ffmpeg or ffprobe failed, or the requested encode is not possible."""
