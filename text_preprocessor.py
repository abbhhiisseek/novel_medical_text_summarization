from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import spacy
import torch
from spacy import logger
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
from scispacy.linking import EntityLinker
import scispacy


@dataclass
class ProcessedText:
    """Container for processed text data"""
    original: str
    cleaned: str
    lemmatized: str
    entities: List[Dict]
    embeddings: np.ndarray
    vector: np.ndarray


class TextPreprocessor:
    def __init__(self, model_name="en_core_sci_lg",
                 bert_model="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"):
        """Initialize text preprocessor with spaCy and BERT models"""
        # Load spaCy model with optimized pipeline
        self.nlp = spacy.load(model_name)

        try:
                # Add UMLS linker if not present
                if "scispacy_linker" not in self.nlp.pipe_names:
                    logger.info("Adding UMLS linker to pipeline")
                    config = {
                        "resolve_abbreviations": True,
                        "linker_name": "umls"
                    }
                    try:
                        self.nlp.add_pipe("scispacy_linker", config=config)
                        logger.info("UMLS linker added successfully")
                    except Exception as e:
                        logger.warning(f"Could not add UMLS linker: {str(e)}")
                        logger.warning("Continuing without UMLS linking capability")

        except ImportError:
            logger.warning("scispacy not found. UMLS linking will not be available")
            logger.warning("Install scispacy with: pip install scispacy")
            logger.warning(
                "And download the UMLS model with: pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_lg-0.5.1.tar.gz")

        # Initialize BERT model and tokenizer with optimizations
        self.tokenizer = AutoTokenizer.from_pretrained(bert_model,use_auth_token="")
        self.bert_model = AutoModel.from_pretrained(bert_model,use_auth_token="")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bert_model.to(self.device)

        # Enable BERT model optimization if on CUDA
        if self.device.type == 'cuda':
            self.bert_model = torch.compile(self.bert_model)

        # Initialize embedding cache
        self.embedding_cache = {}

    def get_bert_embedding(self, text: str) -> np.ndarray:
        """Get BERT embedding for a text snippet with caching"""
        # Check cache first
        cache_key = hash(text)
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]

        # Tokenize and prepare input
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get BERT embedding
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        # Cache the result
        self.embedding_cache[cache_key] = embedding[0]
        return embedding[0]

    def batch_process(self, texts: List[str], batch_size: int = 32) -> List[ProcessedText]:
        """Process multiple texts in batches with optimizations"""
        from tqdm import tqdm
        processed_texts = []

        # Filter out empty or invalid texts
        valid_texts = [text for text in texts if isinstance(text, str) and text.strip()]

        if not valid_texts:
            logger.warning("No valid texts to process in batch")
            return []

        # Process texts in batches using spacy's pipe
        for doc_batch in tqdm(list(self.nlp.pipe(valid_texts, batch_size=batch_size)),
                              desc="Processing texts",
                              total=len(valid_texts)):
            try:
                # Get document-level BERT embedding
                doc_vector = self.get_bert_embedding(doc_batch.text)

                entities = []
                for ent in doc_batch.ents:
                    # Get BERT embedding for entity with caching
                    entity_vector = self.get_bert_embedding(ent.text)

                    entity_info = {
                        "text": ent.text,
                        "label": ent.label_,
                        "lemma": ent.lemma_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "vector": entity_vector.tolist(),
                        "umls_links": []
                    }

                    if ent._.kb_ents:
                        entity_info["umls_links"] = [
                            {"cui": cui, "score": score}
                            for cui, score in ent._.kb_ents[:3]
                        ]

                    entities.append(entity_info)

                processed_texts.append(ProcessedText(
                    original=doc_batch.text,
                    cleaned=doc_batch.text,  # Already cleaned by spaCy
                    lemmatized=" ".join([token.lemma_ for token in doc_batch if not token.is_stop]),
                    entities=entities,
                    embeddings=doc_batch.tensor,
                    vector=doc_vector
                ))

            except Exception as e:
                logger.error(f"Error processing text: {doc_batch.text[:100]}...")
                logger.error(f"Error: {str(e)}")
                continue

        return processed_texts