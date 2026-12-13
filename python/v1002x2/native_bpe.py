"""Specialize the installed Qwen4 renderer's untruncated text encode when tiktoken-backed."""
import sys


def specialize(tokenizer):
    model = getattr(tokenizer, "model", None)
    if model is None or not hasattr(model, "encode"):
        return
    original = tokenizer.encode

    def encode(text, *args, **kwargs):
        if not args and kwargs == {"truncation": False, "add_special_tokens": False} and isinstance(text, str):
            return model.encode(text, allowed_special="all")
        return original(text, *args, **kwargs)

    tokenizer.encode = encode


def bind(mod):
    init = mod.HfRenderer.__init__

    def renderer(self, *args, **kwargs):
        init(self, *args, **kwargs)
        specialize(self.tokenizer)
        print("[native_bpe] Qwen4 untruncated text", file=sys.stderr, flush=True)

    mod.HfRenderer.__init__ = renderer
