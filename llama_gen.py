import json
from collections import defaultdict
from concurrent.futures.thread import ThreadPoolExecutor

import pandas as pd
import requests
from typing import List, Dict, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import numpy as np
from tqdm import tqdm

from llama_handler import LlamaHandler
from query_encoder import AlignedMedicalRetriever
from simplification_metrics import SimplificationMetrics

# Replace with your actual Google Gemini API key
API_KEY = "AIzaSyB4rO46vKbit4dRyFX2fZYT7p7CrQlgqco"

# Google Gemini API Endpoint
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={API_KEY}"

class MedicalSimplificationGenerator:
    def __init__(
            self,
            retriever: AlignedMedicalRetriever,
            api_key: str,
            api_url: str,
            num_workers: int,
            use_llama: bool = True,
            batch_size: int = 8,
            device: Optional[str] = None
    ):
        self.retriever = retriever
        self.api_key = api_key
        self.api_url = api_url
        self.batch_size = batch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize evaluation metrics
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.bert_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        self.bert_model = AutoModelForSequenceClassification.from_pretrained(
            'bert-base-uncased'
        ).to(self.device)

         # Initialize generator (Llama or Gemini)
        if use_llama:
            self.generator = LlamaHandler(device=self.device)
            self._generate_text = self._generate_llama
        else:
            self.api_key = api_key
            self.api_url = api_url
            self._generate_text = self._call_gemini_api

    def _generate_llama(self, prompt: str) -> str:
        return self.generator.generate(prompt)

    def _generate_prompt(self, complex_text: str, retrieved_pairs: List[Dict]) -> str:
        """Create prompt with retrieved context pairs"""
        prompt = """Task: Simplify the following medical text. \n\n"""

        # Add retrieved examples

        for pair in retrieved_pairs:
            if pair['complex'] and pair['simple']:
                prompt += f"Complex: {pair['complex']['text']}\n"
                prompt += f"Simple: {', '.join(s['text'] for s in pair['simple'])}\n\n"


        prompt += f"Now simplify this text:\n{complex_text}\n\nSimplified version:"
        #prompt += f"\n{complex_text}\n\nSimplified version:"
        print(prompt)
        return prompt

    def _call_gemini_api(self, prompt: str) -> str:
        """Call Gemini API for text generation"""
        headers = {
            'Content-Type': 'application/json'
        }

        data = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "temperature": 0.7,
                "topK": 40,
                "topP": 0.95,
                "maxOutputTokens": 1024,
            }
        }

        try:
            response = requests.post(self.api_url, headers=headers, json=data)
            response.raise_for_status()
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
        except Exception as e:
            print(f"API Error: {str(e)}")
            return ""

    def _calculate_metrics(
            self,
            generated: str,
            reference: str
    ) -> Dict[str, float]:
        """Calculate ROUGE, BLEU, BERTScore, SARI, and Flesch-Kincaid"""
        # ROUGE scores
        rouge_scores = self.rouge_scorer.score(reference, generated)

        # BLEU score
        smoothie = SmoothingFunction().method1
        bleu_score = sentence_bleu(
            [reference.split()],
            generated.split(),
            smoothing_function=smoothie
        )

        # BERTScore
        inputs = self.bert_tokenizer(
            [reference, generated],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            similarities = torch.nn.functional.cosine_similarity(
                outputs.logits[0], outputs.logits[1], dim=0
            ).mean().item()

        # Calculate Flesch-Kincaid scores
        fk_original = SimplificationMetrics.calculate_flesch_kincaid(reference)
        fk_simplified = SimplificationMetrics.calculate_flesch_kincaid(generated)

        # Calculate SARI score
        sari_score = SimplificationMetrics.calculate_sari(reference, generated, [reference])

        return {
            'rouge1': rouge_scores['rouge1'].fmeasure,
            'rouge2': rouge_scores['rouge2'].fmeasure,
            'rougeL': rouge_scores['rougeL'].fmeasure,
            'bleu': bleu_score,
            'bert_score': similarities,
            'fk_original': fk_original,
            'fk_simplified': fk_simplified,
            'fk_diff': fk_original - fk_simplified,
            'sari': sari_score
        }

    def process_single(
            self,
            complex_text: str,
            reference_simple: Optional[str] = None,
            k_neighbors: int = 10
    ) -> Dict:
        """Process a single text input"""
        # Get retrieval results
        retrieved = self.retriever.search(complex_text, k=k_neighbors)
        # Generate simplified version
        prompt = self._generate_prompt(complex_text, retrieved)
        simplified = self._call_gemini_api(prompt)

        result = {
            'original': complex_text,
            'simplified': simplified,
            'retrieved_pairs': retrieved
        }

        # Calculate metrics if reference is provided
        if reference_simple:
            result['metrics'] = self._calculate_metrics(simplified, reference_simple)

        return result

    def process_batch(self, batch_df: pd.DataFrame, k_neighbors: int) -> List[Dict]:
        """Process a batch of texts in parallel"""
        results = []
        for _, row in batch_df.iterrows():
            result = self.process_single(
                row['input_text'],
                row['target_text'],
                k_neighbors
            )
            results.append(result)
        return results

    def process_csv(
            self,
            csv_path: str,
            complex_col: str = 'input_text',
            simple_col: str = 'target_text',
            k_neighbors: int = 5
    ) -> Dict:
        """Process CSV file with parallel processing"""
        df = pd.read_csv(csv_path)

        # Split dataframe into batches
        num_batches = len(df) // self.batch_size + (1 if len(df) % self.batch_size else 0)
        batches = [df[i:i + self.batch_size] for i in range(0, len(df), self.batch_size)]

        # Process batches in parallel
        all_results = []
        metrics_sum = defaultdict(float)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [
                executor.submit(self.process_batch, batch, k_neighbors)
                for batch in batches
            ]

            for future in tqdm(futures, total=len(futures), desc="Processing batches"):
                batch_results = future.result()
                all_results.extend(batch_results)

                # Accumulate metrics
                for result in batch_results:
                    if 'metrics' in result:
                        for metric, value in result['metrics'].items():
                            metrics_sum[metric] += value

        # Calculate average metrics
        num_samples = len(all_results)
        avg_metrics = {
            metric: value / num_samples
            for metric, value in metrics_sum.items()
        }

        return {
            'results': all_results,
            'metrics': avg_metrics
        }


# Main execution
if __name__ == "__main__":
    # Initialize components
    retriever = AlignedMedicalRetriever(
        model_path='medical_gat_checkpoints/best_medical_gat.pt',
        index_path='medical_index'
    )

    # Initialize generator with Llama
    generator = MedicalSimplificationGenerator(
        retriever=retriever,
        use_llama=True,  # Use Llama instead of Gemini
        num_workers=4,    # Adjust based on your system
        api_key=API_KEY,
        api_url=GEMINI_URL
    )

    # Process CSV file in parallel
    csv_results = generator.process_csv(
        csv_path="C://Users//abhis//Downloads//train0.5_en.csv",
        complex_col='input_text',
        simple_col='target_text'
    )

    print("\nAverage Metrics:", csv_results['metrics'])
