from typing import List, Dict, Optional
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, BitsAndBytesConfig
import logging
from tqdm import tqdm
import numpy as np
import evaluate
import json

from indexer import MedicalKnowledgeIndex

logger = logging.getLogger(__name__)


class MedicalBatchRetriever:
    def __init__(
            self,
            index: MedicalKnowledgeIndex,
            llama_path: str,
            encoder_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
            device: Optional[str] = None,
            load_in_4bit: bool = True
    ):
        self.index = index
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Setup query encoder (for getting embeddings of new queries)
        self.query_tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.query_encoder = AutoModel.from_pretrained(encoder_name).to(self.device)

        self.projection = torch.nn.Linear(768, 256).to(self.device)

        # Setup LLaMA
        logger.info(f"Loading LLaMA from {llama_path}...")
        quantization_config = None
        if load_in_4bit and self.device == 'cuda':
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )

        self.llm_tokenizer = AutoTokenizer.from_pretrained(llama_path)
        if self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        self.llm = AutoModelForCausalLM.from_pretrained(
            llama_path,
            device_map='auto',
            torch_dtype=torch.float16,
            quantization_config=quantization_config,
            trust_remote_code=True
        )

        # Load metrics
        self.rouge = evaluate.load('rouge')
        self.bleu = evaluate.load('bleu')
        self.bert_score = evaluate.load('bertscore')

    def encode_query(self, text: str) -> np.ndarray:
        """Get embedding for new query text"""
        inputs = self.query_tokenizer(
            text,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.no_grad():


            outputs = self.query_encoder(**inputs)
            # Keep the output as a tensor
            embedding = outputs.last_hidden_state[:, 0]  # Tensor of shape: [1, 768]
            print("Query embedding shape:", embedding.shape)
            print("FAISS index dimension:", self.index.embedding_dim)
            # Project to 256 dimensions
            projected_embedding = self.projection(embedding)
            # Now convert to numpy after projection
            projected_embedding = projected_embedding.cpu().numpy().astype(np.float32)
        return projected_embedding

    def format_context(self, retrieved_nodes: List[Dict]) -> str:
        """Format retrieved nodes into context string"""
        context_parts = []

        # Group by source type
        complex_nodes = [n for n in retrieved_nodes if n['source_type'] == 'COMPLEX']
        simple_nodes = [n for n in retrieved_nodes if n['source_type'] == 'SIMPLE']

        # Format complex nodes
        if complex_nodes:
            context_parts.append("\nTechnical Medical Context:")
            for node in complex_nodes:
                context_parts.append(f"- [{node['similarity_score']:.3f}] {node['text']}")
                if node['umls_links']:
                    umls = "; ".join(f"{u['name']} ({u['cui']})" for u in node['umls_links'][:2])
                    context_parts.append(f"  UMLS: {umls}")

        # Format simple nodes
        if simple_nodes:
            context_parts.append("\nSimplified Medical Context:")
            for node in simple_nodes:
                context_parts.append(f"- [{node['similarity_score']:.3f}] {node['text']}")

        return "\n".join(context_parts)

    def generate_simplified(
            self,
            text: str,
            context: str,
            max_new_tokens: int = 512
    ) -> str:
        """Generate simplified text using LLaMA"""
        prompt = f"""Below is a medical text followed by relevant medical knowledge context. Use this context to create a simplified version that is easier to understand while maintaining medical accuracy.

Medical Text to Simplify:
{text}

Relevant Medical Knowledge:
{context}

Simplified Version:"""

        inputs = self.llm_tokenizer(prompt, return_tensors='pt').to(self.device)

        with torch.inference_mode():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
                do_sample=True
            )

        simplified = self.llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return simplified[len(prompt):].strip()

    def process_single(
            self,
            text: str,
            k_neighbors: int = 5,
            reference: Optional[str] = None
    ) -> Dict:
        """Process single text with optional reference for metrics"""
        # Get text embedding and search
        query_embedding = self.encode_query(text)
        retrieved = self.index.search(
            query_embedding,
            k=k_neighbors,
            min_score=0.5
        )

        # Format context and generate
        context = self.format_context(retrieved)
        simplified = self.generate_simplified(text, context)

        result = {
            'original': text,
            'simplified': simplified,
            'context_nodes': retrieved
        }

        # Calculate metrics if reference provided
        if reference:
            result['metrics'] = self.calculate_metrics([simplified], [reference])

        return result

    def calculate_metrics(
            self,
            predictions: List[str],
            references: List[str]
    ) -> Dict[str, float]:
        """Calculate all metrics"""
        metrics = {}

        # ROUGE scores
        rouge_output = self.rouge.compute(
            predictions=predictions,
            references=references
        )
        metrics.update({
            f"rouge_{k}": v.mid.fmeasure
            for k, v in rouge_output.items()
        })

        # BLEU score
        bleu_output = self.bleu.compute(
            predictions=predictions,
            references=[[r] for r in references]
        )
        metrics['bleu'] = bleu_output['bleu']

        # BERTScore
        bert_output = self.bert_score.compute(
            predictions=predictions,
            references=references,
            model_type="microsoft/deberta-xlarge-mnli"
        )
        metrics['bert_score_f1'] = sum(bert_output['f1']) / len(bert_output['f1'])

        return metrics

    def process_csv(
            self,
            csv_path: str,
            complex_col: str = 'complex',
            simple_col: str = 'simple',
            batch_size: int = 8,
            k_neighbors: int = 5,
            save_results: bool = True
    ) -> Dict:
        """Process CSV file of complex-simple pairs"""
        # Load data
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} pairs from {csv_path}")

        results = []
        all_predictions = []
        all_references = []

        # Process in batches
        for i in tqdm(range(0, len(df), batch_size), desc="Processing batches"):
            batch_df = df.iloc[i:i + batch_size]

            for _, row in batch_df.iterrows():
                complex_text = row[complex_col]
                simple_text = row[simple_col]

                # Process text
                result = self.process_single(
                    complex_text,
                    k_neighbors=k_neighbors,
                    reference=simple_text
                )
                results.append(result)

                # Collect for metrics
                all_predictions.append(result['simplified'])
                all_references.append(simple_text)

            # Log intermediate metrics
            if (i + batch_size) % 50 == 0:
                metrics = self.calculate_metrics(all_predictions, all_references)
                logger.info(f"\nIntermediate metrics at {i + batch_size} samples:")
                for k, v in metrics.items():
                    logger.info(f"{k}: {v:.4f}")

        # Calculate final metrics
        final_metrics = self.calculate_metrics(all_predictions, all_references)

        # Save results if requested
        if save_results:
            output = {
                'results': results,
                'metrics': final_metrics
            }
            with open('simplification_results.json', 'w') as f:
                json.dump(output, f, indent=2)

        return {
            'results': results,
            'metrics': final_metrics
        }

loaded_index = MedicalKnowledgeIndex.load('medical_index')

# Initialize retriever
retriever = MedicalBatchRetriever(
    index=loaded_index ,
    llama_path="meta-llama/Llama-3.1-8B",  # Local path or HF model name
    load_in_4bit=True  # For memory efficiency
)

# Single text example
result = retriever.process_single(
    text=""" Background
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
studies that may provide helpful data in the near future.""",
    k_neighbors=5
)
print(f"Original: {result['original']}")
print(f"Simplified: {result['simplified']}")
print("\nContext used:")
for node in result['context_nodes']:
    print(f"[{node['source_type']}] {node['text']}")

# Process CSV file with metrics
'''results = retriever.process_csv(
    csv_path='test_pairs.csv',
    complex_col='complex_text',
    simple_col='simple_text',
    batch_size=8,
    k_neighbors=5
)

print("\nFinal Metrics:")
for metric, value in results['metrics'].items():
    print(f"{metric}: {value:.4f}")'''