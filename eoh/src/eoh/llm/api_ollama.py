"""Ollama-backed implementation of EoH's local LLM interface."""

import logging
import time

from ollama import Client

from .api_local_llm import InterfaceLocalLLM

logger = logging.getLogger("eoh")


class OllamaInterface(InterfaceLocalLLM):
    """Use Ollama's chat API while keeping EoH's local-interface contract."""

    def __init__(
        self,
        url: str,
        model: str,
        timeout: int = 180,
        temperature: float = 0.8,
    ):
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
                reply = response.message.content
                if not reply:
                    raise ValueError("Ollama returned an empty response")
                return reply
            except Exception as e:
                logger.debug(
                    "Ollama error (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    e,
                )
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        logger.warning("Ollama request failed after %d attempts.", max_retries)
        return None
