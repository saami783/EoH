from eoh import LLMConfig
from eoh.llm.api_ollama import OllamaInterface


def configure_ollama_llm(host: str, model: str, timeout: int = 180, temperature: float = 0.8) -> LLMConfig:
    """Configure EoH to instantiate the custom Ollama local interface."""
    return LLMConfig(
        use_local=True,
        local_url=host,
        timeout=timeout,
        local_interface_cls=OllamaInterface,
        local_interface_kwargs={"model": model, "temperature": temperature},
    )
