from .nodes import TextPreserveNode

NODE_CLASS_MAPPINGS = {
    "TextPreserveNode": TextPreserveNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TextPreserveNode": "Text Preserve Preprocessor (OCR)"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]