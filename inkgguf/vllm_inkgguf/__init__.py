"""Run llama.cpp GGUF quantized Inkling-2-Mini weights inside vLLM (general plugin)."""


def register() -> None:
    import os

    if os.environ.get("VLLM_INKGGUF"):
        from .patches import install

        install()
