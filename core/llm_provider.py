from typing import Optional, Dict, Any
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from config.settings import settings


PROVIDER_CONFIGS: Dict[str, Dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "description": "OpenAI Official",
    },
    "azure": {
        "base_url": "https://{resource}.openai.azure.com",
        "description": "Azure OpenAI",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "description": "DeepSeek",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "description": "Zhipu (GLM)",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "description": "Alibaba Qwen (Tongyi)",
    },
    "moonshot": {
        "base_url": "https://api.moonshot.cn/v1",
        "description": "Moonshot (Kimi)",
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "description": "SiliconFlow",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "description": "Ollama (Local)",
    },
    "custom": {
        "base_url": "",
        "description": "Custom OpenAI-Compatible API",
    },
}


class LLMProvider:
    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs,
    ):
        self.provider = provider or settings.llm_provider
        self.model_name = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_kwargs = kwargs

        if self.provider not in PROVIDER_CONFIGS:
            raise ValueError(
                f"Unknown provider: {self.provider}. "
                f"Supported: {list(PROVIDER_CONFIGS.keys())}"
            )

    def get_llm(self) -> BaseChatModel:
        provider_config = PROVIDER_CONFIGS[self.provider]
        effective_base_url = self.base_url or provider_config["base_url"]

        if self.provider == "ollama":
            return self._create_ollama_llm(effective_base_url)

        if self.provider == "azure":
            return self._create_azure_llm()

        return self._create_openai_compatible_llm(effective_base_url)

    def _create_openai_compatible_llm(self, base_url: str) -> ChatOpenAI:
        return ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            base_url=base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **self.extra_kwargs,
        )

    def _create_azure_llm(self):
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=self.model_name,
            api_key=self.api_key,
            azure_endpoint=self.base_url,
            api_version=self.extra_kwargs.get("api_version", "2024-10-21"),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def _create_ollama_llm(self, base_url: str) -> ChatOpenAI:
        return ChatOpenAI(
            model=self.model_name,
            api_key="ollama",
            base_url=base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **self.extra_kwargs,
        )

    @classmethod
    def list_providers(cls) -> Dict[str, str]:
        return {k: v["description"] for k, v in PROVIDER_CONFIGS.items()}

    @classmethod
    def get_default_model(cls, provider: str) -> str:
        defaults = {
            "openai": "gpt-4.1",
            "azure": "gpt-4o",
            "deepseek": "deepseek-chat",
            "zhipu": "glm-4",
            "qwen": "qwen-max",
            "moonshot": "moonshot-v1-8k",
            "siliconflow": "Qwen/Qwen2.5-72B-Instruct",
            "ollama": "qwen2.5",
        }
        return defaults.get(provider, "gpt-4.1")


def create_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.7,
    **kwargs,
) -> BaseChatModel:
    llm_provider = LLMProvider(
        provider=provider,
        model=model,
        temperature=temperature,
        **kwargs,
    )
    return llm_provider.get_llm()
