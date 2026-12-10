"""Falcon Perception nodes for ComfyUI."""

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

if __package__:
    try:
        from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    except ModuleNotFoundError as exc:
        # Imported outside ComfyUI: expose no nodes instead of failing.
        # Inside ComfyUI `comfy` and `folder_paths` always exist.
        if exc.name not in ("comfy", "folder_paths"):
            raise
# else: loaded as a plain module (pytest run from the repository root), so no nodes.

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
