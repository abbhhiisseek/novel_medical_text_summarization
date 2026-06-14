import faiss
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_faiss_search(index_path: str = 'medical_index/faiss.index'):
    """Test FAISS search directly"""
    # Load the index
    index = faiss.read_index(index_path)
    logger.info(f"Loaded index with {index.ntotal} vectors of dimension {index.d}")

    # Create a test query
    query = np.random.randn(1, index.d).astype('float32')
    faiss.normalize_L2(query)

    # Perform search
    k = 5
    scores, indices = index.search(query, k)

    logger.info("Search Results:")
    logger.info(f"Scores: {scores[0]}")
    logger.info(f"Indices: {indices[0]}")

    return scores, indices


if __name__ == "__main__":
    test_faiss_search()