import requests
import json
import torch
import pandas as pd
import numpy as np
import logging
from tqdm import tqdm
import evaluate
from typing import List, Dict, Optional

from indexer import MedicalKnowledgeIndex

logger = logging.getLogger(__name__)

# Replace with your actual Google Gemini API key
API_KEY = ""

# Google Gemini API Endpoint
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={API_KEY}"


class GeminiRetriever:
    def __init__(
            self,
            index,
            encoder_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
            device: Optional[str] = None,
    ):
        self.index = index
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Setup encoder models
        self.setup_encoders(encoder_name)

        # Load evaluation metrics
        self.setup_metrics()

    def setup_encoders(self, encoder_name):
        from transformers import AutoTokenizer, AutoModel
        self.query_tokenizer = AutoTokenizer.from_pretrained(encoder_name, use_auth_token="")
        self.query_encoder = AutoModel.from_pretrained(encoder_name, use_auth_token="").to(self.device)
        self.projection = torch.nn.Linear(768, 256).to(self.device)

    def setup_metrics(self):
        self.rouge = evaluate.load('rouge')
        self.bleu = evaluate.load('bleu')
        self.bert_score = evaluate.load('bertscore')

    def encode_query(self, text: str) -> np.ndarray:
        inputs = self.query_tokenizer(
            text,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.query_encoder(**inputs)
            embedding = outputs.last_hidden_state[:, 0]
            return self.projection(embedding).cpu().numpy().astype(np.float32)

    def format_context(self, retrieved_nodes: List[Dict]) -> str:
        context_parts = []
        complex_nodes = [n for n in retrieved_nodes if n['source_type'] == 'COMPLEX']
        simple_nodes = [n for n in retrieved_nodes if n['source_type'] == 'SIMPLE']

        if complex_nodes:
            context_parts.append("\nTechnical Medical Context:")
            for node in complex_nodes:
                context_parts.append(f"- [{node['similarity_score']:.3f}] {node['text']}")
                if node.get('umls_links'):
                    umls = "; ".join(f"{u['name']} ({u['cui']})" for u in node['umls_links'][:2])
                    context_parts.append(f"  UMLS: {umls}")

        if simple_nodes:
            context_parts.append("\nSimplified Medical Context:")
            for node in simple_nodes:
                context_parts.append(f"- [{node['similarity_score']:.3f}] {node['text']}")

        return "\n".join(context_parts)

    def generate_simplified(self, text: str, context: str) -> str:
        """Generate simplified medical text using Google Gemini API via requests."""
        prompt = f"""
        Below is a medical text followed by relevant medical knowledge context. 
        Use this context to create a simplified version that is easier to understand while maintaining medical accuracy.
        The simplified version should be clear and accessible to a general audience while preserving important medical details.

        Medical Text to Simplify:
        {text}

        Relevant Medical Knowledge:
        {context}

        Simplified Version:
        """

        # Prepare the request payload
        payload = {
            "contents": [{"parts": [{"text": prompt}]}]
        }

        headers = {"Content-Type": "application/json"}

        # Send request to Google Gemini API
        response = requests.post(GEMINI_URL, headers=headers, data=json.dumps(payload))

        # Handle API response
        if response.status_code == 200:
            result = response.json()
            return result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
        else:
            print(f"Error {response.status_code}: {response.text}")
            return "Error: Failed to generate response."

    def process_single(self, text: str, k_neighbors: int = 5, reference: Optional[str] = None) -> Dict:
        query_embedding = self.encode_query(text)
        retrieved = self.index.search(query_embedding, k=k_neighbors, min_score=0.005)
        context = self.format_context(retrieved)
        simplified = self.generate_simplified(text, context)
        result = {
            'original': text,
            'simplified': simplified,
            'context_nodes': retrieved
        }
        if reference:
            result['metrics'] = self.calculate_metrics([simplified], [reference])
        return result

    def calculate_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        metrics = {}
        rouge_output = self.rouge.compute(predictions=predictions, references=references)
        metrics.update({f"rouge_{k}": v.mid.fmeasure for k, v in rouge_output.items()})
        bleu_output = self.bleu.compute(predictions=predictions, references=[[r] for r in references])
        metrics['bleu'] = bleu_output['bleu']
        bert_output = self.bert_score.compute(predictions=predictions, references=references,
                                              model_type="microsoft/deberta-xlarge-mnli")
        metrics['bert_score_f1'] = sum(bert_output['f1']) / len(bert_output['f1'])
        return metrics


def main():
    loaded_index = MedicalKnowledgeIndex.load('medical_index')
    # After loading the index
    print(f"FAISS index dimension: {loaded_index.embedding_dim}")
    print(f"FAISS index total vectors: {loaded_index.index.ntotal}")
    retriever = GeminiRetriever(index=loaded_index)

    # Example medical text to simplify
    medical_text = """
  Background
Organ injury is a common and severe complication of cardiac surgery that contributes to the majority of deaths. There are no effective
treatment or prevention strategies. It has been suggested that innate immune system activation may have a causal role in organ injury. A
wide range of organ protection interventions targeting the innate immune response have been evaluated in randomised controlled trials
(RCTs) in adult cardiac surgery patients, with inconsistent results in terms of effectiveness.
Objectives
The aim of the review was to summarise the results of RCTs of organ protection interventions targeting the innate immune response in adult
cardiac surgery. The review considered whether the interventions had a treatment effect on inflammation, important clinical outcomes,
or both.
Search methods
CENTRAL, MEDLINE, Embase, conference proceedings and two trial registers were searched on October 2022 together with reference
checking to identify additional studies.
Selection criteria
RCTs comparing organ protection interventions targeting the innate immune response versus placebo or no treatment in adult patients
undergoing cardiac surgery where the treatment effect on innate immune activation and on clinical outcomes of interest were reported.
Data collection and analysis
Searches, study selection, quality assessment, and data extractions were performed independently by pairs of authors. The primary
inflammation outcomes were peak IL-6 and IL-8 concentrations in blood post-surgery. The primary clinical outcome was in-hospital or 30-
day mortality. Treatment effects were expressed as risk ratios (RR) and standardised mean difference (SMD) with 95% confidence intervals
(CI). Meta-analyses were performed using random effects models, and heterogeneity was assessed using I2.
Main results
A total of 40,255 participants from 328 RCTs were included in the synthesis. The effects of treatments on IL-6 (SMD -0.77, 95% CI -0.97 to
-0.58, I2 = 92%) and IL-8 (SMD -0.92, 95% CI -1.20 to -0.65, I2 = 91%) were unclear due to heterogeneity. Heterogeneity for inflammation
outcomes persisted across multiple sensitivity and moderator analyses. The pooled treatment effect for in-hospital or 30-day mortality
was RR 0.78, 95% CI 0.68 to 0.91, I2 = 0%, suggesting a significant clinical benefit. There was little or no treatment effect on mortality when
analyses were restricted to studies at low risk of bias. Post hoc analyses failed to demonstrate consistent treatment effects on inflammation
and clinical outcomes. Levels of certainty for pooled treatment effects on the primary outcomes were very low.
Authors' conclusions
A systematic review of RCTs of organ protection interventions targeting innate immune system activation did not resolve uncertainty as to
the effectiveness of these treatments, or the role of innate immunity in organ injury following cardiac surgery.
    """

    result = retriever.process_single(text=medical_text, k_neighbors=5)

    print(f"Original: {result['original']}")
    print(f"Simplified: {result['simplified']}")
    print("\nContext used:")
    for node in result['context_nodes']:
        print(f"[{node['source_type']}] {node['text']}")


if __name__ == "__main__":
    main()
