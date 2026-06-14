import gc
import json
import logging
import pickle
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time
from typing import Dict, List, Optional

import pandas as pd
import torch
from neo4j import GraphDatabase
from torch_geometric.data import HeteroData

from text_preprocessor import TextPreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Evidence:
    source: str
    timestamp: float
    confidence: float
    context: str


class BayesianMedicalKG:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password",
                 batch_size=100, load_existing=False):

        if hasattr(self, 'driver'):
            self.driver.close()

        """Initialize the Neo4j-based Bayesian Medical Knowledge Domain."""
        self.driver = GraphDatabase.driver(uri, auth=(user, password), encrypted=False)

        # Test connection explicitly
        with self.driver.session() as session:
            result = session.run("RETURN 1 as test")
            test_value = result.single()["test"]
            print(f"Connection test successful: {test_value}")

        self.batch_size = batch_size
        self._processed_docs = set()  # Initialize empty set
        self.embedding_cache = {}

        # Always initialize preprocessor regardless of load_existing
        self.preprocessor = TextPreprocessor()

        if not load_existing:
            self._setup_schema()
        else:
            # Load processed documents from Neo4j
            self._load_processed_docs()

    def _load_processed_docs(self):
        """Load set of processed document IDs from Neo4j"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (d:Document)
                WHERE d.processed = true
                RETURN d.id as doc_id
            """)
            self._processed_docs = {record['doc_id'] for record in result}
            logger.info(f"Loaded {len(self._processed_docs)} processed documents from database")



    def _bulk_link_entities(self, session, doc_ids):
        """Link complex and simple entities in bulk"""
        timestamp = datetime.now().timestamp()

        for doc_id in doc_ids:
            # Link entities
            session.run("""
                MATCH (c1:Concept)-[:APPEARS_IN]->(d:Document {id: $doc_id})
                WHERE c1.source_type = 'COMPLEX'
                MATCH (c2:Concept)-[:APPEARS_IN]->(d)
                WHERE c2.source_type = 'SIMPLE'
                AND c1 <> c2
                MATCH (c1)-[r1:HAS_UMLS]->(u:UMLS)<-[r2:HAS_UMLS]-(c2)
                WITH c1, c2, u, r1, r2
                MERGE (c1)-[r:HAS_SIMPLE_FORM]->(c2)
                SET r.confidence = (r1.confidence + r2.confidence) / 2,
                    r.updated = timestamp()
            """, {'doc_id': doc_id})

            # Mark document as processed
            session.run("""
                MATCH (d:Document {id: $doc_id})
                SET d.processed = true,
                    d.processed_at = $timestamp
            """, {'doc_id': doc_id, 'timestamp': timestamp})

            # Update in-memory set
            self._processed_docs.add(doc_id)

    def save_state(self, path: str):
        """Save knowledge domain state"""
        # Refresh processed docs from database before saving
        self._load_processed_docs()

        state = {
            'embedding_cache': self.embedding_cache,
            'graph_stats': self.get_graph_stats(),
            'processed_docs': list(self._processed_docs),  # Convert set to list for serialization
            'last_timestamp': datetime.now().timestamp()
        }

        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def load_state(self, path: str):
        """Load knowledge domain state"""
        with open(path, 'rb') as f:
            state = pickle.load(f)

        self.embedding_cache = state['embedding_cache']
        # Load processed docs from database instead of saved state
        self._load_processed_docs()

        return state['graph_stats']

    def _setup_schema(self):
        """Set up Neo4j schema with constraints and indexes."""
        with self.driver.session() as session:
            # Create constraints
            constraints = [
                "CREATE CONSTRAINT unique_concept IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE",
                "CREATE CONSTRAINT unique_cui IF NOT EXISTS FOR (u:UMLS) REQUIRE u.cui IS UNIQUE",
                "CREATE CONSTRAINT unique_doc IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE"
            ]

            # Create indexes
            indexes = [
                "CREATE INDEX concept_text IF NOT EXISTS FOR (c:Concept) ON (c.text)",
                "CREATE INDEX concept_likelihood IF NOT EXISTS FOR (c:Concept) ON (c.likelihood)",
                "CREATE INDEX concept_lemma IF NOT EXISTS FOR (c:Concept) ON (c.lemma)"
            ]

            for query in constraints + indexes:
                session.run(query)

    def process_csv_batch(self, data, is_path=True, worker_batch_size=10):
        """Process CSV data in efficient batches with parallel processing."""
        from concurrent.futures import ThreadPoolExecutor
        import math

        if is_path:
            df = pd.read_csv(data)
        else:
            df = data

        complex_col = 'abstract_text'
        simple_col = 'plain_language_text'

        # Ensure text columns are strings and handle NaN values
        df[complex_col] = df[complex_col].astype(str).replace('nan', '')
        df[simple_col] = df[simple_col].astype(str).replace('nan', '')

        # Filter out empty texts
        valid_mask = (df[complex_col].str.strip() != '') & (df[simple_col].str.strip() != '')
        df = df[valid_mask]

        total_rows = len(df)
        num_batches = math.ceil(total_rows / self.batch_size)
        logger.info(f"Processing {total_rows} valid rows in {num_batches} batches")

        def process_worker_batch(worker_batch_df):
            try:
                # Process texts in smaller chunks for memory efficiency
                complex_texts = self.preprocessor.batch_process(
                    worker_batch_df[complex_col].tolist(),
                    batch_size=worker_batch_size
                )
                simple_texts = self.preprocessor.batch_process(
                    worker_batch_df[simple_col].tolist(),
                    batch_size=worker_batch_size
                )
                return complex_texts, simple_texts, worker_batch_df.index
            except Exception as e:
                logger.error(f"Error in worker batch: {str(e)}")
                return None

        # Process in main batches
        with ThreadPoolExecutor(max_workers=3) as executor:
            for start_idx in range(0, total_rows, self.batch_size):
                end_idx = min(start_idx + self.batch_size, total_rows)
                batch = df.iloc[start_idx:end_idx]

                # Split batch into smaller worker batches
                worker_batches = []
                for i in range(0, len(batch), worker_batch_size):
                    worker_batch = batch.iloc[i:i + worker_batch_size]
                    worker_batches.append(worker_batch)

                # Process worker batches in parallel
                futures = []
                for worker_batch in worker_batches:
                    future = executor.submit(process_worker_batch, worker_batch)
                    futures.append(future)

                # Collect results and update graph
                with self.driver.session() as session:
                    for future in futures:
                        result = future.result()
                        if result is not None:
                            complex_texts, simple_texts, indices = result
                            doc_ids = [f"doc_{idx}" for idx in indices]
                            self._process_batch(complex_texts, simple_texts, indices)

                logger.info(f"Processed batch {start_idx // self.batch_size + 1}/{num_batches}")

                # Clear memory
                gc.collect()

    def process_csv_incremental(self, csv_path: str):
        """Process CSV incrementally, only adding new entries"""
        df = pd.read_csv(csv_path)
        complex_col = 'abstract_text'
        simple_col = 'plain_language_text'

        # Ensure text columns are strings and handle NaN values
        df[complex_col] = df[complex_col].astype(str).replace('nan', '')
        df[simple_col] = df[simple_col].astype(str).replace('nan', '')

        # Filter out empty texts
        valid_mask = (df[complex_col].str.strip() != '') & (df[simple_col].str.strip() != '')
        df = df[valid_mask]

        # Refresh processed docs from database
        self._load_processed_docs()

        # Filter out already processed documents
        doc_ids = [f"doc_{idx}" for idx in df.index]
        new_indices = [i for i, doc_id in enumerate(doc_ids) if doc_id not in self._processed_docs]
        new_docs = df.iloc[new_indices] if new_indices else pd.DataFrame()

        if len(new_docs) > 0:
            logger.info(f"Found {len(new_docs)} new valid documents to process")
            self.process_csv_batch(new_docs, is_path=False)  # Pass DataFrame directly
        else:
            logger.info("No new documents to process")

    '''def process_csv_incremental(self, csv_path: str):
        """Process CSV incrementally, only adding new entries"""
        df = pd.read_csv(csv_path)
        complex_col = 'abstract_text'
        simple_col = 'plain_language_text'

        # Filter out already processed documents
        new_docs = df[~df.index.map(lambda x: f"doc_{x}").isin(self._processed_docs)]

        if len(new_docs) > 0:
            logger.info(f"Found {len(new_docs)} new documents to process")
            self.process_csv_batch(csv_path)  # Will only process new documents
        else:
            logger.info("No new documents to process")'''

    def _process_batch(self, complex_texts, simple_texts, doc_indices):
        """Process a batch of preprocessed texts"""
        with self.driver.session() as session:
            # Create document nodes
            doc_ids = [f"doc_{idx}" for idx in doc_indices]
            timestamp = datetime.now().timestamp()

            # Bulk create/update nodes and relationships
            self._bulk_create_documents(session, doc_ids, timestamp)
            self._bulk_create_entities(session, complex_texts, simple_texts, doc_ids)
            self._bulk_link_entities(session, doc_ids)

    def to_pytorch_geometric(self, include_embeddings=True) -> HeteroData:
        """Convert knowledge graph to PyTorch Geometric format"""
        data = HeteroData()

        with self.driver.session() as session:
            # Get all nodes
            result = session.run("""
                MATCH (n)
                WHERE n:Concept OR n:UMLS
                RETURN n.id as id, labels(n) as labels, 
                       n.text as text, n.likelihood as likelihood,
                       n.vector as vector
            """)

            # Process nodes
            concept_nodes = []
            umls_nodes = []
            node_mapping = {}

            for record in result:
                node_id = record['id']
                node_mapping[node_id] = len(node_mapping)

                features = [
                    float(record['likelihood'] if record['likelihood'] is not None else 0.5)
                ]

                if include_embeddings and record['vector']:
                    features.extend(record['vector'])

                if 'Concept' in record['labels']:
                    concept_nodes.append(features)
                else:
                    umls_nodes.append(features)

            # Add node features to data object
            if concept_nodes:
                data['concept'].x = torch.tensor(concept_nodes, dtype=torch.float)
            if umls_nodes:
                data['umls'].x = torch.tensor(umls_nodes, dtype=torch.float)

            # Get edges
            result = session.run("""
                MATCH (n)-[r]->(m)
                WHERE type(r) IN ['HAS_UMLS', 'HAS_SIMPLE_FORM']
                RETURN n.id as source, m.id as target,
                       type(r) as type, r.confidence as weight
            """)

            # Process edges
            edge_dict = defaultdict(list)

            for record in result:
                source_idx = node_mapping[record['source']]
                target_idx = node_mapping[record['target']]
                edge_type = record['type']
                weight = float(record['weight'] if record['weight'] is not None else 0.5)

                edge_dict[edge_type].append([
                    source_idx, target_idx, weight
                ])

            # Add edges to data object
            for edge_type, edges in edge_dict.items():
                if edges:
                    edges = torch.tensor(edges, dtype=torch.float)
                    data[edge_type].edge_index = edges[:, :2].t().long()
                    data[edge_type].edge_attr = edges[:, 2].unsqueeze(1)

        return data

    def _bulk_create_documents(self, session, doc_ids: List[str], timestamp: float):
        """Create document nodes in bulk"""
        session.run("""
            UNWIND $docs as doc
            MERGE (d:Document {id: doc.id})
            ON CREATE SET d.created_at = $timestamp
        """, {
            'docs': [{'id': id} for id in doc_ids],
            'timestamp': timestamp
        })

    def _bulk_create_entities(self, session, complex_texts, simple_texts, doc_ids):
        """Create entities and their relationships in bulk with chunking"""
        timestamp = datetime.now().timestamp()
        chunk_size = 50  # Smaller chunk size to manage memory better

        def process_chunk(entities_chunk, umls_links_chunk):
            # Bulk create/update concepts
            session.run("""
                UNWIND $entities as entity
                MERGE (c:Concept {text: entity.text})
                ON CREATE SET
                    c.id = randomUUID(),
                    c.prior = 0.5,
                    c.likelihood = 0.5,
                    c.type = entity.type,
                    c.source_type = entity.source_type,
                    c.lemma = entity.lemma,
                    c.vector = entity.vector,
                    c.first_seen = entity.timestamp,
                    c.evidence_count = 0
                ON MATCH SET
                    c.last_seen = entity.timestamp
                WITH c, entity
                MATCH (d:Document {id: entity.doc_id})
                MERGE (c)-[r:APPEARS_IN]->(d)
                ON CREATE SET r.confidence = 0.8
            """, {'entities': entities_chunk})

            # Bulk create UMLS relationships if any exist
            if umls_links_chunk:
                session.run("""
                    UNWIND $links as link
                    MERGE (u:UMLS {cui: link.cui})
                    WITH u, link
                    MATCH (c:Concept {text: link.text})
                    MERGE (c)-[r:HAS_UMLS]->(u)
                    ON CREATE SET r.confidence = link.score
                """, {'links': umls_links_chunk})

        # Prepare all entity data
        all_entities = []
        all_umls_links = []

        for texts, doc_id, source_type in [
            (complex_texts, doc_ids, 'COMPLEX'),
            (simple_texts, doc_ids, 'SIMPLE')
        ]:
            for text, doc_id in zip(texts, doc_ids):
                for entity in text.entities:
                    # Store entity vector in cache
                    if entity['vector']:
                        self.embedding_cache[entity['text']] = entity['vector']

                    all_entities.append({
                        'text': entity['text'],
                        'lemma': entity['lemma'],
                        'type': entity['label'],
                        'doc_id': doc_id,
                        'source_type': source_type,
                        'vector': entity['vector'],
                        'timestamp': timestamp
                    })

                    for link in entity['umls_links']:
                        all_umls_links.append({
                            'text': entity['text'],
                            'cui': link['cui'],
                            'score': link['score']
                        })

        # Process in chunks
        for i in range(0, len(all_entities), chunk_size):
            entities_chunk = all_entities[i:i + chunk_size]
            umls_links_chunk = all_umls_links[i:i + chunk_size] if all_umls_links else []

            # Add retry logic for robustness
            max_retries = 3
            retry_delay = 2  # seconds

            for attempt in range(max_retries):
                try:
                    process_chunk(entities_chunk, umls_links_chunk)
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    logger.warning(f"Attempt {attempt + 1} failed, retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff


    '''def _bulk_link_entities(self, session, doc_ids):
        """Link complex and simple entities in bulk"""
        for doc_id in doc_ids:
            session.run("""
                MATCH (c1:Concept)-[:APPEARS_IN]->(d:Document {id: $doc_id})
                WHERE c1.source_type = 'COMPLEX'
                MATCH (c2:Concept)-[:APPEARS_IN]->(d)
                WHERE c2.source_type = 'SIMPLE'
                AND c1 <> c2
                MATCH (c1)-[r1:HAS_UMLS]->(u:UMLS)<-[r2:HAS_UMLS]-(c2)
                WITH c1, c2, u, r1, r2
                MERGE (c1)-[r:HAS_SIMPLE_FORM]->(c2)
                SET r.confidence = (r1.confidence + r2.confidence) / 2,
                    r.updated = timestamp()
            """, {'doc_id': doc_id})

            # Mark document as processed
            session.run("""
                MATCH (d:Document {id: $doc_id})
                SET d.processed = true,
                    d.processed_at = timestamp()
            """, {'doc_id': doc_id})'''

    def get_graph_stats(self) -> Dict:
        """Get statistics about the knowledge graph"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (n)
                WITH labels(n) as type, count(n) as count
                RETURN collect({type: type, count: count}) as node_stats
            """)
            node_stats = result.single()['node_stats']

            result = session.run("""
                MATCH ()-[r]->()
                WITH type(r) as type, count(r) as count
                RETURN collect({type: type, count: count}) as edge_stats
            """)
            edge_stats = result.single()['edge_stats']

            return {
                'nodes': node_stats,
                'edges': edge_stats,
                'total_nodes': sum(stat['count'] for stat in node_stats),
                'total_edges': sum(stat['count'] for stat in edge_stats),
                'embedding_cache_size': len(self.embedding_cache)
            }

    def get_simple_forms(self, complex_term: str,
                         confidence_threshold: float = 0.5) -> List[Dict]:
        """Get simplified forms of a complex term."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c1:Concept {text: $text})-[r:HAS_SIMPLE_FORM]->(c2:Concept)
                WHERE r.confidence >= $threshold
                RETURN c2.text as simple_form, 
                       r.confidence as confidence,
                       c2.likelihood as likelihood,
                       c2.vector as vector
                ORDER BY r.confidence DESC
            """, {
                'text': complex_term,
                'threshold': confidence_threshold
            })
            return [dict(record) for record in result]

    def get_concept_info(self, concept_text: str) -> Optional[Dict]:
        """Get comprehensive information about a concept."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Concept {text: $text})
                OPTIONAL MATCH (c)-[r:HAS_UMLS]->(u:UMLS)
                OPTIONAL MATCH (c)-[s:HAS_SIMPLE_FORM]->(simple:Concept)
                RETURN c.text as text,
                       c.type as type,
                       c.likelihood as likelihood,
                       c.evidence_count as evidence_count,
                       c.vector as vector,
                       collect(distinct {cui: u.cui, confidence: r.confidence}) as umls_links,
                       collect(distinct {text: simple.text, confidence: s.confidence}) 
                       as simple_forms
            """, {'text': concept_text})
            record = result.single()
            return dict(record) if record else None

    def close(self):
        """Close the Neo4j connection."""
        self.driver.close()


# Example usage
if __name__ == "__main__":
    import os

    # Neo4j connection parameters
    neo4j_params = {
        "uri": "bolt://localhost:7687",
        "user": "neo4j",
        "password": "Iamgod123*",
        "batch_size": 100
    }

    csv_path = 'extracted_texts.csv'
    state_path = 'medical_kd_state.pkl'

    # Preview the CSV structure
    df_preview = pd.read_csv(csv_path, nrows=1)
    complex_col = 'abstract_text'  # CSV column for complex text
    simple_col = 'plain_language_text'  # CSV column for simple text

    # Check if we're loading existing state
    if os.path.exists(state_path):
        print(f"Loading existing knowledge domain from {state_path}")
        kd = BayesianMedicalKG(
            **neo4j_params,
            load_existing=True
        )
        stats_before = kd.load_state(state_path)
        print("Current graph statistics:")
        print(json.dumps(stats_before, indent=2))

        # Process new entries incrementally
        print(f"\nProcessing new entries from {csv_path}")
        kd.process_csv_incremental(csv_path)

    else:
        print("Initializing new knowledge domain")
        kd = BayesianMedicalKG(**neo4j_params)

        # Process entire CSV
        print(f"Processing {csv_path}")
        kd.process_csv_batch(csv_path)

    # Get updated statistics
    stats_after = kd.get_graph_stats()
    print("\nUpdated graph statistics:")
    print(json.dumps(stats_after, indent=2))

    # Convert to PyTorch Geometric format
    print("\nConverting to PyTorch Geometric format...")
    graph_data = kd.to_pytorch_geometric(include_embeddings=True)
    print(f"Graph data created")

    # Save the updated state
    print(f"\nSaving state to {state_path}")
    kd.save_state(state_path)

    # Example query
    test_term = 'perioperative corticosteroids'
    print(f"\nTesting simplified forms for: {test_term}")
    simple_forms = kd.get_simple_forms(test_term)
    if simple_forms:
        print("\nSimplified forms found:")
        for form in simple_forms:
            print(f"- {form['simple_form']} (confidence: {form['confidence']:.2f})")
    else:
        print("No simplified forms found")

    # Close connection
    kd.close()