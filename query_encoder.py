import json

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
import logging
import faiss
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from indexer import MedicalKnowledgeIndex
from text_preprocessor import TextPreprocessor, ProcessedText
from gnn_processor import MedicalGATProcessor

logger = logging.getLogger(__name__)


class AlignedMedicalRetriever:
    def __init__(
            self,
            model_path: str,
            index_path: str,
            kd_driver=None,  # Optional Neo4j driver for relationships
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
        with open(Path(index_path) / "metadata.json", 'r') as f:
            metadata = json.load(f)
            embedding_dim = metadata['embedding_dim']

        self.index = MedicalKnowledgeIndex(embedding_dim=embedding_dim)
        self.index = self.index.load(index_path)

    def create_query_graph(self, processed: ProcessedText) -> HeteroData:
        """Create query graph with proper attention mechanism"""
        import math
        data = HeteroData()
        entity_vectors = []
        attention_scores = None
        attention_weights = None
        umls_weights = None

        if not processed.entities:
            vector = torch.zeros(768, device=self.device)
        else:
            # Get vectors and UMLS weights
            entity_vectors = []
            umls_weights = []

            for entity in processed.entities:
                if entity['vector']:
                    entity_vectors.append(torch.tensor(entity['vector'], device=self.device))
                else:
                    entity_vectors.append(torch.zeros(768, device=self.device))

                # Get UMLS weight (average of scores if available, default 0.5)
                weight = (sum(link['score'] for link in entity['umls_links']) / len(entity['umls_links'])
                          if entity['umls_links'] else 0.5)
                umls_weights.append(weight)

            if len(entity_vectors) > 1:
                # Stack vectors and prepare weights
                stacked_vectors = torch.stack(entity_vectors)  # [n, 768]
                umls_weights = torch.tensor(umls_weights, device=self.device)  # [n]

                # Create query vector (use mean of vectors)
                query = torch.mean(stacked_vectors, dim=0, keepdim=True)  # [1, 768]

                # Compute scaled dot-product attention
                d_k = stacked_vectors.size(-1)
                attention_scores = torch.matmul(query, stacked_vectors.t()) / math.sqrt(d_k)  # [1, n]

                # Add scaling to make UMLS weights comparable to attention scores
                umls_scale = math.sqrt(d_k)
                normalized_umls = F.softmax(umls_weights / umls_scale, dim=-1)  # [n]
                combined_scores = attention_scores + normalized_umls.unsqueeze(0)  # [1, n]

                # Get final attention weights
                attention_weights = F.softmax(combined_scores, dim=-1)  # [1, n]

                # Compute final vector
                vector = torch.matmul(attention_weights, stacked_vectors).squeeze(0)  # [768]
            else:
                vector = entity_vectors[0]

        # Add likelihood using average UMLS confidence when available
        if isinstance(umls_weights, (list, torch.Tensor)) and len(umls_weights) > 0:
            if isinstance(umls_weights, list):
                likelihood = torch.tensor([sum(umls_weights) / len(umls_weights)], device=self.device)
            else:
                likelihood = torch.tensor([umls_weights.mean().item()], device=self.device)
        else:
            likelihood = torch.tensor([0.5], device=self.device)

        features = torch.cat([vector, likelihood])

        # Create matching graph structure
        data['concept'].x = features.unsqueeze(0)
        data['umls'].x = torch.zeros(1, 769, device=self.device)

        # Add empty edges (matching GNN structure)
        data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_index = torch.empty(2, 0).long()
        data['concept', 'HAS_UMLS', 'umls'].edge_index = torch.empty(2, 0).long()
        data['umls', 'rev_HAS_UMLS', 'concept'].edge_index = torch.empty(2, 0).long()

        # Add enhanced metadata
        data.entity_info = {
            'num_entities': len(processed.entities),
            'entity_types': [entity['label'] for entity in processed.entities],
            'umls_links': [entity['umls_links'] for entity in processed.entities],
            'attention_scores': attention_scores.cpu().numpy() if len(entity_vectors) > 1 else None,
            'attention_weights': attention_weights.cpu().numpy() if len(entity_vectors) > 1 else None,
            'umls_weights': umls_weights if 'umls_weights' in locals() else None
        }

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
        query_graph = self.create_query_graph(processed)

        with torch.no_grad():
            # Forward through model
            outputs = self.model(query_graph)

            # Get complex node embedding
            query_embedding = outputs['embeddings']['concept'][0]

            # Normalize
            normalized = F.normalize(query_embedding.unsqueeze(0), p=2, dim=1)

            return normalized.cpu().numpy()

    def search(self, text: str, k: int = 10, min_score: float = 0.5) -> List[Dict]:
        """Search using indexer's search method"""
        """Search using indexer's search method"""
        query_embedding = self.encode_query(text)
        return self.index.search(query_embedding, k=k, min_score=min_score)

    def process_single(self, text: str, k_neighbors: int = 10, min_score: float = 0.01) -> Dict:
        """Process query using indexer's paired search results"""
        retrieved = self.search(text, k=k_neighbors, min_score=min_score)

        print(f"\nQuery: {text[:100]}...")
        print("\nRetrieved pairs:")
        for pair in retrieved:
            print(f"\nPair [Score: {pair['score']:.3f}]")
            if pair['complex']:
                print(f"Complex: {pair['complex']['text']}")
                if pair['complex'].get('umls_links'):
                    print("UMLS:", "; ".join(f"{u['name']} ({u['cui']})"
                                             for u in pair['complex']['umls_links'][:2]))

                print("Simple forms:")
                for simple in pair['simple']:
                    print(f"- {simple['text']}")
                    if simple.get('umls_links'):
                        print("  UMLS:", "; ".join(f"{u['name']} ({u['cui']})"
                                                   for u in simple['umls_links'][:2]))

        return {
            'original': text,
            'retrieved_pairs': retrieved,
            'query_embedding': self.encode_query(text)
        }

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
Commercial video games are a vastly popular form of recreational activity. Whilst concerns persist regarding possible negative eLects of
video games, they have been suggested to provide cognitive benefits to users. They are also frequently employed as control interventions
in comparisons of more complex cognitive or psychological interventions. If independently eLective, video games - being both engaging
and relatively inexpensive - could provide a much more cost-eLective add-on intervention to standard treatment when compared to costly,
cognitive interventions.
Objectives
To review the eLects of video games (alone or as an additional intervention) compared to standard care alone or other interventions
including, but not limited to, cognitive remediation or cognitive behavioural therapy for people with schizophrenia or schizophrenia-like
illnesses.
Search methods
We searched the Cochrane Schizophrenia Group's Study-Based Register of Trials (March 2017, August 2018, August 2019).
Selection criteria
Randomised controlled trials focusing on video games for people with schizophrenia or schizophrenia-like illnesses.
Data collection and analysis
Review authors extracted data independently. For binary outcomes we calculated risk ratio (RR) with its 95% confidence interval (CI) on
an intention-to-treat basis. For continuous data we calculated the mean diLerence (MD) between groups and its CI. We employed a fixedeLect model for analyses. We assessed risk of bias for the included studies and created a 'Summary of findings' table using GRADE.
Main results
This review includes seven trials conducted between 2009 and 2018 (total = 468 participants, range 32 to 121). Study duration varied
from six weeks to twelve weeks. All interventions in the included trials were given in addition to standard care, including prescribed
medication. In trials video games tend to be the control for testing eLicacy of complex, cognitive therapies; only two small trials evaluated
commercial video games as the intervention. We categorised video game interventions into 'non-exergame' (played statically) and
'exergame' (the players use bodily movements to control the game). Our main outcomes of interest were clinically important changes in:
general functioning, cognitive functioning, socialfunctioning,mental state,qualityoflife, andphysicalfitness aswell as clinically important
adverse eLects.
We found no clear diLerence between non-exergames and cognitive remediation in general functioning scores (StraussCarpenterOutcome
Scale) (MD 0.42, 95% CI −0.62 to 1.46; participants = 86; studies = 1, very low-quality evidence) or social functioning scores (Specific Levels of
Functioning Scale) (MD −3.13, 95% CI -40.17 to 33.91; participants = 53; studies = 1, very low-quality evidence). There was a clear diLerence
favouring cognitive remediation for cognitive functioning (improved on at least one domain of MATRICS Consensus Cognitive Battery Test)
(RR 0.58, 95% CI 0.34 to 0.99; participants = 42; studies = 1, low-quality evidence). For mental state, Positive and Negative Syndrome Scale
(PANSS) overall scores showed no clear diLerence between treatment groups (MD 0.20, 95% CI −3.89 to 4.28; participants = 269; studies =
4, low-quality evidence). Quality of life ratings (Quality of Life Scale) similarly showed no clear intergroup diLerence (MD 0.01, 95% CI −0.40
to 0.42; participants = 87; studies = 1, very low-quality evidence). Adverse eLects were not reported; we chose leaving the study early as a
proxy measure. The attrition rate by end of treatment was similar between treatment groups (RR 0.96, 95% CI 0.87 to 1.06; participants =
395; studies = 5, low-quality evidence).
One small trial compared exergames with standard care, but few outcomes were reported. No clear diLerence between interventions was
seen for cognitive functioning (measured by MATRICS Consensus Cognitive Battery Test) (MD 2.90, 95% CI -1.27 to 7.07; participants = 33;
studies = 1, low-quality evidence), however a benefit in favour of exergames was found for average change in physical fitness (aerobic
fitness) (MD 3.82, 95% CI 1.75 to 5.89; participants = 33; studies = 1, low-quality evidence). Adverse eLects were not reported; we chose
leaving the study early as a proxy measure. The attrition rate by end of treatment was similar between treatment groups (RR 1.06, 95% CI
0.75 to 1.51; participants = 33; studies = 1).
Another small trial compared exergames with non-exergames. Only one of our main outcomes was reported - physical fitness, which was
measured by average time taken to walk 3 metres. No clear intergroup diLerence was identified at six-week follow-up (MD −0.50, 95% CI
−1.17 to 0.17; participants = 28; studies = 1, very low-quality evidence).
No trials reported adverse eLects. We chose leaving the study early as a proxy outcome.
Authors' conclusions
Our results suggest that non-exergames may have a less beneficial eLect on cognitive functioning than cognitive remediation, but have
comparable eLects for all other outcomes. These data are from a small number of trials, and the evidence is graded as of low or very low
quality and is very likely to change with more data. It is diLicult to currently establish if the more sophisticated cognitive approaches do
any more good - or harm - than 'static' video games for people with schizophrenia.
Where players use bodily movements to control the game (exergames), there is very limited evidence suggesting a possible benefit of
exergames compared to standard care in terms of cognitive functioning and aerobic fitness. However, this finding must be replicated in
trials with a larger sample size and that are conducted over a longer time frame.
We cannot draw any firm conclusions regarding the eLects of video games until more high-quality evidence is available. There are ongoing
studies that may provide helpful data in the near future.
    """

    # Process query (no training needed)
    result = retriever.process_single(query, k_neighbors=5)

    print(f"\nQuery: {query[:100]}...")
    print("\nRetrieved pairs:")
    for pair in result['retrieved_pairs']:
        print(f"\nPair [Score: {pair['score']:.3f}]")
        if pair['complex']:
            print(f"Complex: {pair['complex']['text']}")
            if pair['complex'].get('umls_links'):
                print("UMLS:", "; ".join(f"{u['name']} ({u['cui']})"
                                         for u in pair['complex']['umls_links'][:2]))

            print("Simple forms:")
            for simple in pair['simple']:
                print(f"- {simple['text']}")
                if simple.get('umls_links'):
                    print("  UMLS:", "; ".join(f"{u['name']} ({u['cui']})"
                                               for u in simple['umls_links'][:2]))


if __name__ == "__main__":
    main()