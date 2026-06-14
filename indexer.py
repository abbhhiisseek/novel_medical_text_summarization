import json
import os
from collections import defaultdict
from typing import List, Optional, Dict

import numpy as np

from kg import BayesianMedicalKG
import torch
import logging
import faiss

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalKnowledgeIndex:
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.node_info = {}
        self.id_to_idx = {}
        self.complex_mask = None
        self.simple_mask = None

    def build_from_saved_embeddings(self, embeddings_path: str, kd: BayesianMedicalKG):
        """Build index from saved GNN embeddings with sequential indexing and relationships"""
        try:
            # Load embeddings
            logger.info("Loading GNN embeddings...")
            data = torch.load(embeddings_path, weights_only=True, map_location='cpu')
            concept_embeddings = data['embeddings'].get('concept')

            if concept_embeddings is None:
                raise ValueError("No concept embeddings found in saved data")

            concept_embeddings = concept_embeddings.numpy()
            num_concepts = len(concept_embeddings)
            logger.info(f"Loaded {num_concepts} concept embeddings")

            # Initialize masks
            self.complex_mask = np.zeros(num_concepts, dtype=bool)
            self.simple_mask = np.zeros(num_concepts, dtype=bool)

            # First get all relationships
            logger.info("Querying Neo4j for complex-simple relationships...")
            with kd.driver.session() as session:
                pairs_result = session.run("""
                    MATCH (c1:Concept)-[r:HAS_SIMPLE_FORM]->(c2:Concept)
                    WHERE c1.source_type = 'COMPLEX' AND c2.source_type = 'SIMPLE'
                    RETURN 
                        c1.id as complex_id, 
                        c1.text as complex_text,
                        c2.id as simple_id, 
                        c2.text as simple_text,
                        r.confidence as confidence
                """)

                # Store relationships in both directions
                complex_to_simple = defaultdict(list)
                simple_to_complex = {}

                for r in pairs_result:
                    complex_to_simple[r['complex_id']].append({
                        'id': r['simple_id'],
                        'text': r['simple_text'],
                        'confidence': r['confidence']
                    })
                    simple_to_complex[r['simple_id']] = {
                        'id': r['complex_id'],
                        'text': r['complex_text'],
                        'confidence': r['confidence']
                    }

            # Then get all nodes in order
            logger.info("Querying Neo4j for ordered node information...")
            with kd.driver.session() as session:
                result = session.run("""
                    // First get complex nodes in order
                    MATCH (c1:Concept)-[r1:HAS_SIMPLE_FORM]->(c2:Concept)
                    WHERE c1.source_type = 'COMPLEX' AND c2.source_type = 'SIMPLE'
                    WITH DISTINCT c1
                    ORDER BY c1.id
                    WITH collect(c1) as complex_nodes

                    // Then get simple nodes in order
                    MATCH (c1:Concept)-[r1:HAS_SIMPLE_FORM]->(c2:Concept)
                    WHERE c1.source_type = 'COMPLEX' AND c2.source_type = 'SIMPLE'
                    WITH complex_nodes, c2
                    ORDER BY c2.id
                    WITH complex_nodes, collect(DISTINCT c2) as simple_nodes

                    // Combine in same order as GNN
                    WITH complex_nodes + simple_nodes as all_nodes
                    UNWIND all_nodes as c
                    RETURN c.id as id,
                           c.text as text,
                           c.source_type as source_type,
                           c.likelihood as likelihood,
                           c.lemma as lemma,
                           [(c)-[r:HAS_UMLS]->(u:UMLS) | {
                               cui: u.cui,
                               name: u.name,
                               confidence: r.confidence
                           }] as umls_links
                """)
                nodes = list(result)

            # Verify alignment
            if len(nodes) != len(concept_embeddings):
                raise ValueError(
                    f"Mismatch between number of embeddings ({len(concept_embeddings)}) "
                    f"and number of nodes ({len(nodes)})"
                )

            # Build index with sequential indexing
            logger.info("Building aligned index with relationships...")
            for idx, node in enumerate(nodes):
                # Store node info with sequential index and relationships
                self.node_info[idx] = {
                    'id': node['id'],
                    'text': node['text'],
                    'source_type': node['source_type'],
                    'likelihood': float(node['likelihood']) if node['likelihood'] is not None else 0.5,
                    'lemma': node['lemma'],
                    'umls_links': node['umls_links'],
                    'is_complex': node['source_type'] == 'COMPLEX',
                    'is_simple': node['source_type'] == 'SIMPLE',
                    # Add relationship information
                    'pairs': complex_to_simple[node['id']] if node['source_type'] == 'COMPLEX'
                    else [simple_to_complex[node['id']]] if node['id'] in simple_to_complex else []
                }
                self.id_to_idx[node['id']] = idx

                # Update masks
                if node['source_type'] == 'COMPLEX':
                    self.complex_mask[idx] = True
                elif node['source_type'] == 'SIMPLE':
                    self.simple_mask[idx] = True

            # Add normalized embeddings to FAISS
            logger.info("Adding normalized embeddings to FAISS index...")
            embeddings_to_add = concept_embeddings.copy()
            faiss.normalize_L2(embeddings_to_add)
            self.index.add(embeddings_to_add)

            # Verify final state
            self._verify_index_state()

            logger.info(f"Successfully built aligned index with {len(concept_embeddings)} vectors")
            logger.info(f"Complex concepts: {np.sum(self.complex_mask)}")
            logger.info(f"Simple concepts: {np.sum(self.simple_mask)}")
            logger.info(f"Complex-Simple pairs: {len(complex_to_simple)}")

            return self

        except Exception as e:
            logger.error(f"Error building index: {str(e)}")
            raise

    def _verify_index_state(self):
        """Verify the integrity of the index state"""
        # Check sizes match
        if self.index.ntotal != len(self.node_info):
            raise ValueError(f"Index size ({self.index.ntotal}) doesn't match node info size ({len(self.node_info)})")

        # Verify sequential indexing
        expected_indices = set(range(len(self.node_info)))
        actual_indices = set(self.node_info.keys())
        if expected_indices != actual_indices:
            raise ValueError("Node info indices are not sequential")

        # Verify id_to_idx mapping
        if len(self.id_to_idx) != len(self.node_info):
            raise ValueError("ID to index mapping size mismatch")

        logger.info(f"Index state verified. Total vectors: {self.index.ntotal}")
        logger.info(f"Node info indices range: 0-{max(self.node_info.keys())}")



    def _cleanup_failed_build(self):
        """Clean up resources in case of failed build"""
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Reset index
        self.node_info.clear()
        self.id_to_idx.clear()
        self.complex_mask = None
        self.simple_mask = None
    def _save_verification_data(self):
        """Save data for verifying alignment"""
        verification = {
            'node_order': [
                {
                    'idx': idx,
                    'id': info['id'],
                    'source_type': info['source_type'],
                    'is_complex': info['is_complex'],
                    'is_simple': info['is_simple']
                }
                for idx, info in self.node_info.items()
            ]
        }
        with open('index_verification.json', 'w') as f:
            json.dump(verification, f, indent=2)

    def verify_alignment(self, embeddings_path: str):
        """Verify index alignment with original embeddings"""
        if self.complex_mask is None or self.simple_mask is None:
            raise ValueError("Masks not initialized. Run build_from_saved_embeddings first.")

        data = torch.load(embeddings_path, weights_only=True, map_location='cpu')
        num_embeddings = len(data['embeddings']['concept'])

        if num_embeddings != len(self.complex_mask):
            raise ValueError(
                f"Number of embeddings ({num_embeddings}) doesn't match "
                f"mask length ({len(self.complex_mask)})"
            )

        complex_count = self.complex_mask.sum()
        simple_count = self.simple_mask.sum()
        total_count = len(self.node_info)

        if complex_count + simple_count != total_count:
            raise ValueError(
                f"Mask count mismatch. Complex: {complex_count}, "
                f"Simple: {simple_count}, Total: {total_count}"
            )

        logger.info("Index alignment verified successfully")
        logger.info(f"Verified {complex_count} complex and {simple_count} simple nodes")

    def search(self, query_embedding: np.ndarray, k: int = 10, min_score: float = 5) -> List[Dict]:
        """Search for similar nodes and their pairs"""
        try:
            # Normalize query
            query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(query_embedding)

            # Get more results to account for pairs
            scores, indices = self.index.search(query_embedding, k * 2)

            # Process results
            results = []
            processed_pairs = set()  # Track to avoid duplicates

            for idx, score in zip(indices[0], scores[0]):
                if score < min_score:
                    continue

                node = self.node_info[int(idx)]
                node_id = node['id']

                # Skip if we've already processed this pair
                pair_key = (node_id, 'complex' if node['is_complex'] else 'simple')
                if pair_key in processed_pairs:
                    continue

                # Create pair result
                pair_result = {
                    'score': float(score),
                    'complex': None,
                    'simple': []
                }

                if node['is_complex']:
                    pair_result['complex'] = node
                    pair_result['simple'] = node['pairs']  # Already stored pairs
                else:  # simple node
                    complex_info = node['pairs'][0]  # Get parent complex
                    if complex_info:
                        complex_node = self.node_info[self.id_to_idx[complex_info['id']]]
                        pair_result['complex'] = complex_node
                        pair_result['simple'] = [node]

                if pair_result['complex'] is not None:  # Only add complete pairs
                    results.append(pair_result)
                    processed_pairs.add((node_id, 'complex' if node['is_complex'] else 'simple'))

                    # Add reverse pair to processed set
                    if node['is_complex']:
                        for simple in pair_result['simple']:
                            processed_pairs.add((simple['id'], 'simple'))
                    else:
                        processed_pairs.add((pair_result['complex']['id'], 'complex'))

                if len(results) >= k:
                    break

            return sorted(results, key=lambda x: x['score'], reverse=True)[:k]

        except Exception as e:
            logger.error(f"Error in search: {str(e)}")
            return []

    def save(self, save_dir: str):
        """Save index and metadata"""
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(save_dir / "faiss.index"))

        # Save node information and mappings
        metadata = {
            'node_info': self.node_info,
            'id_to_idx': self.id_to_idx,
            'embedding_dim': self.embedding_dim   # Store dimension for loading
        }

        with open(save_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved index and metadata to {save_dir}")

    @classmethod
    def load(cls, load_dir: str) -> 'MedicalKnowledgeIndex':
        """Load saved index and metadata with index conversion"""
        load_dir = Path(load_dir)

        # Load metadata first to get dimension
        with open(load_dir / "metadata.json", 'r') as f:
            metadata = json.load(f)

        # Create instance with correct dimension
        instance = cls(embedding_dim=metadata['embedding_dim'])

        # Load FAISS index
        instance.index = faiss.read_index(str(load_dir / "faiss.index"))

        # Convert string indices to integers in node_info
        instance.node_info = {
            int(idx): info for idx, info in metadata['node_info'].items()
        }

        # Convert string indices to integers in id_to_idx
        instance.id_to_idx = {
            k: int(v) for k, v in metadata['id_to_idx'].items()
        }

        # Verify the loaded state
        if instance.index.ntotal != len(instance.node_info):
            raise ValueError(
                f"Mismatch between FAISS vectors ({instance.index.ntotal}) "
                f"and node info entries ({len(instance.node_info)})"
            )

        # Verify sequential indexing
        expected_indices = set(range(instance.index.ntotal))
        actual_indices = set(instance.node_info.keys())
        if expected_indices != actual_indices:
            logger.error("Non-sequential indices detected in loaded data")
            logger.error(f"Expected range: 0-{max(expected_indices)}")
            logger.error(f"Actual range: {min(actual_indices)}-{max(actual_indices)}")
            raise ValueError("Non-sequential indices in loaded data")

        logger.info(f"Loaded index with {len(instance.node_info)} nodes")
        logger.info(f"Node index range: 0-{max(instance.node_info.keys())}")

        return instance


import torch
from typing import Dict
from pathlib import Path


def create_medical_index(
        kd: BayesianMedicalKG,
        gnn_embeddings_path: str,
        save_dir: str
) -> MedicalKnowledgeIndex:
    """Create and save medical knowledge index from GNN embeddings"""

    # Load GNN embeddings to get dimension
    data = torch.load(gnn_embeddings_path)
    embedding_dim = data['embeddings']['concept'].shape[1]

    # Initialize index
    index = MedicalKnowledgeIndex(embedding_dim=embedding_dim)

    # Build index from embeddings
    index.build_from_saved_embeddings(
        embeddings_path=gnn_embeddings_path,
        kd=kd
    )

    # Verify alignment
    index.verify_alignment(gnn_embeddings_path)

    # Save index
    index.save(save_dir)
    logger.info(f"Saved index to {save_dir}")

    return index


# Usage example:
if __name__ == "__main__":
    # Initialize Neo4j connection
    kd = BayesianMedicalKG(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="Iamgod123*"
    )

    # Create and save index
    index = create_medical_index(
        kd=kd,
        gnn_embeddings_path='medical_kg_embeddings.pt',  # Your GNN embeddings
        save_dir='medical_index'
    )

    '''# Initialize retriever with the index
    retriever = MedicalBatchRetriever(
        index=index,
        llama_path="path/to/llama/weights",  # or HF model name
        load_in_4bit=True  # For memory efficiency
    )

    # Test single example
    result = retriever.process_single(
        text="The patient presents with acute myocardial infarction...",
        k_neighbors=5
    )

    print("\nOriginal:", result['original'])
    print("\nSimplified:", result['simplified'])
    print("\nContext used:")
    for node in result['context_nodes']:
        print(f"[{node['source_type']}] Score: {node['similarity_score']:.3f}")
        print(f"Text: {node['text']}")
        if node['umls_links']:
            print("UMLS:", "; ".join(f"{u['name']} ({u['cui']})" for u in node['umls_links'][:2]))
        print()

    # Process CSV file
    results = retriever.process_csv(
        csv_path='test_pairs.csv',
        complex_col='complex_text',
        simple_col='simple_text',
        batch_size=8
    )

    print("\nFinal Metrics:")
    for metric, value in results['metrics'].items():
        print(f"{metric}: {value:.4f}"'''