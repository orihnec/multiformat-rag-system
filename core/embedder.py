from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from config.settings import settings


class BGEEmbedder(Embeddings):
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
    ):
        model_name = model_name or settings.embedding_model
        device = device or settings.embedding_device
        self.batch_size = batch_size or settings.embedding_batch_size

        self.model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=True,
        )
        self.model_name = model_name
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embedding[0].tolist()

    def embed_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        if not texts:
            return np.array([])

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )
        return embeddings

    @property
    def model_card(self) -> str:
        return f"BGE-M3 ({self.model_name}) | dim={self.dimension} | device={self.model.device}"
