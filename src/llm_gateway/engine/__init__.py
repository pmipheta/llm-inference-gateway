"""AMD ROCm inference engine used for local portfolio experiments.

This is a deliberately small Hugging Face Transformers server, not a replacement for a
high-throughput engine such as vLLM. It exists so an AMD Windows machine with ROCm PyTorch
can serve two open-weight models through the same OpenAI-compatible adapter.
"""
