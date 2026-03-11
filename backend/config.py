from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llama_base_url: str = "https://llama.ai.rkth.io"
    default_temperature: float = 0.1
    default_top_p: float = 0.9
    default_top_k: int = 40
    default_min_p: float = 0.05
    default_repeat_penalty: float = 1.1
    default_n_predict: int = 512
    default_seed: int = 42
    code_exec_timeout: int = 10


settings = Settings()
