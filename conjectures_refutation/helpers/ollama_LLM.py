import logging
import time
from ollama import Client
from eoh import LLMConfig
from eoh.llm.api_local_llm import InterfaceLocalLLM

logger = logging.getLogger('eoh')


class OllamaInterface(InterfaceLocalLLM):
    def __init__(self, url: str, model: str, timeout: int = 180, temperature: float = 0.8):
        super().__init__(url, timeout=timeout)
        self.client = Client(host=url, timeout=timeout)
        self.model = model
        self.temperature = temperature

    def get_response(self, content: str, max_retries: int = 5) -> str | None:
        content = content.strip()
        for attempt in range(max_retries):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": content}],
                    options={"temperature": self.temperature},
                )
                reply = response["message"]["content"]
                if not reply:
                    raise ValueError("Ollama a renvoyé une réponse vide")
                return reply
            except Exception as e:
                logger.debug("Erreur Ollama (tentative %d/%d): %s", attempt + 1, max_retries, e)
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        logger.warning("Échec de l'appel Ollama après %d tentatives.", max_retries)
        return None


def configure_ollama_llm(host: str, model: str, timeout: int = 180, temperature: float = 0.8) -> LLMConfig:
    """Branche directement Ollama sur EoH avec le modèle spécifié."""

    InterfaceLocalLLM.__init__ = lambda self, url, timeout=timeout: OllamaInterface.__init__(
        self, url, model=model, timeout=timeout, temperature=temperature
    )
    InterfaceLocalLLM.get_response = OllamaInterface.get_response

    return LLMConfig(
        use_local=True,
        local_url=host,
        timeout=timeout,
    )