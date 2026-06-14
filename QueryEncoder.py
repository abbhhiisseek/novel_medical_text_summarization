import json

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
import logging
import faiss
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from text_preprocessor import TextPreprocessor, ProcessedText
from gnn_processor import MedicalGATProcessor

logger = logging.getLogger(__name__)


class AlignedMedicalRetriever:
    def __init__(
            self,
            model_path: str,
            index_path: str,
            device: Optional[str] = None
    ):
        """Initialize retriever with pre-trained model and index"""
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Load preprocessor (same as used in KG)
        self.preprocessor = TextPreprocessor()

        # Load trained GNN model
        logger.info(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)

        self.model = MedicalGATProcessor(
            concept_in_dim=checkpoint['model_config']['concept_in_dim'],
            umls_in_dim=checkpoint['model_config']['umls_in_dim'],
            hidden_dim=checkpoint['model_config']['hidden_dim'],
            num_heads=checkpoint['model_config']['num_heads'],
            num_layers=checkpoint['model_config']['num_layers']
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # Load index and metadata
        logger.info(f"Loading index from {index_path}")
        self.faiss_index = faiss.read_index(str(Path(index_path) / "faiss.index"))

        with open(Path(index_path) / "metadata.json", 'r') as f:
            self.metadata = json.load(f)

        logger.info(f"Loaded {self.faiss_index.ntotal} vectors")

    def _create_query_graph(self, processed: ProcessedText) -> HeteroData:
        """Create query graph matching GNN structure"""
        data = HeteroData()

        # Extract features (same as GNN)
        if not processed.entities:
            vector = torch.zeros(768, device=self.device)
        else:
            vector = torch.tensor(
                processed.entities[0]['vector'] if processed.entities[0]['vector'] else [0] * 768,
                device=self.device
            )

        # Add likelihood (matching GNN)
        likelihood = torch.tensor([0.5], device=self.device)
        features = torch.cat([vector, likelihood])

        # Create matching graph structure
        data['concept'].x = features.unsqueeze(0)
        data['umls'].x = torch.zeros(1, 769, device=self.device)

        # Add empty edges (matching GNN structure)
        data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_index = torch.empty(2, 0).long()
        data['concept', 'HAS_UMLS', 'umls'].edge_index = torch.empty(2, 0).long()
        data['umls', 'rev_HAS_UMLS', 'concept'].edge_index = torch.empty(2, 0).long()

        # Add confidence dictionaries
        data.confidence_dict = {
            ('concept', 'HAS_SIMPLE_FORM', 'concept'): torch.tensor([]),
            ('concept', 'HAS_UMLS', 'umls'): torch.tensor([]),
            ('umls', 'rev_HAS_UMLS', 'concept'): torch.tensor([])
        }

        data.edge_attr_dict = {
            edge_type: torch.empty(0, 2)
            for edge_type in data.confidence_dict.keys()
        }

        # Add masks
        data['concept'].complex_mask = torch.tensor([True])
        data['concept'].simple_mask = torch.tensor([False])

        return data

    def encode_query(self, text: str) -> np.ndarray:
        """Encode query using GNN (no training needed)"""
        # Process text
        processed = self.preprocessor.batch_process([text])[0]
        query_graph = self._create_query_graph(processed)

        with torch.no_grad():
            # Forward through model
            outputs = self.model(query_graph)

            # Get complex node embedding
            query_embedding = outputs['embeddings']['concept'][0]

            # Normalize
            normalized = F.normalize(query_embedding.unsqueeze(0), p=2, dim=1)

            return normalized.cpu().numpy()

    def search(self, text: str, k: int = 5, min_score: float = 0.1) -> List[Dict]:
        """Search for similar nodes"""
        # Get query embedding
        query_embedding = self.encode_query(text)

        # Search FAISS
        scores, indices = self.faiss_index.search(query_embedding, k)

        # Get metadata
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if score < min_score:
                continue

            node_info = self.metadata['node_info'][str(idx)]
            node_info['similarity_score'] = float(score)
            results.append(node_info)

        return results

    def process_single(
            self,
            text: str,
            k_neighbors: int = 5,
            min_score: float = 0.1
    ) -> Dict:
        """Process single query with retrieval"""
        retrieved = self.search(text, k=k_neighbors, min_score=min_score)

        result = {
            'original': text,
            'retrieved_nodes': retrieved,
            'query_embedding': self.encode_query(text)
        }

        return result


def main():
    """End-to-end example"""

    # Initialize retriever
    retriever = AlignedMedicalRetriever(
        model_path='medical_gat_checkpoints/best_medical_gat.pt',
        index_path='medical_index'
    )

    # Example query
    query = """
    Background
    Commercial video games are a vastly popular form of recreational activity. Whilst concerns persist regarding possible negative effects of
    video games, they have been suggested to provide cognitive benefits to users.
    """

    # Process query (no training needed)
    result = retriever.process_single(query, k_neighbors=5)

    # Print results
    print(f"\nQuery: {query[:100]}...")
    print("\nRetrieved nodes:")
    for node in result['retrieved_nodes']:
        print(f"\n[{node['source_type']}] Score: {node['similarity_score']:.3f}")
        print(f"Text: {node['text']}")
        if node.get('umls_links'):
            print("UMLS:", "; ".join(f"{u['name']} ({u['cui']})" for u in node['umls_links'][:2]))


if __name__ == "__main__":
    main()