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
from transformers import T5ForConditionalGeneration, T5Tokenizer


# Replace with your actual Google Gemini API key
API_KEY = ""

# Google Gemini API Endpoint
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={API_KEY}"

class MedicalSimplificationGenerator:
    def __init__(
            self,
            retriever: AlignedMedicalRetriever,
            num_workers: int,
            api_key: str,
            api_url: str,
            use_llama: bool = False,
            use_t5: bool = True,
            batch_size: int = 8,
            device: Optional[str] = None
    ):
        self.num_workers = num_workers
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

        if use_t5:
            self.t5_tokenizer = T5Tokenizer.from_pretrained("t5-base",use_auth_token="")
            self.t5_model = T5ForConditionalGeneration.from_pretrained("t5-base",use_auth_token="").to(self.device)
            self._generate_text = self._generate_t5
        else:
            # Fallback to other generators if desired (e.g., Llama or Gemini)
            raise ValueError("Only T5 generation is implemented in this configuration.")

    def _generate_t5(self, prompt: str) -> str:
        # Format prompt for T5
        formatted_prompt = f"simplify: {prompt}"

        # Encode and generate
        input_ids = self.t5_tokenizer.encode(formatted_prompt, return_tensors="pt", truncation=True, max_length=512).to(
            self.device)

        outputs = self.t5_model.generate(
            input_ids,
            max_length=1024,
            num_beams=5,
            do_sample=True,  # Enable sampling
            early_stopping=True,
            temperature=0.7,
            top_k=40,
            top_p=0.95,
            no_repeat_ngram_size=2  # Prevent repetition
        )

        simplified_text = self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return simplified_text


    def _generate_llama(self, prompt: str) -> str:
        return self.generator.generate(prompt)

    def _generate_prompt(self, complex_text: str, retrieved_pairs: List[Dict]) -> str:
        """Create a simpler prompt for T5"""
        prompt = ""

        # Add up to 2 most relevant examples
        for pair in retrieved_pairs:
            if pair['complex'] and pair['simple']:
                prompt += f"{pair['complex']['text']} => {', '.join(s['text'] for s in pair['simple'])}\n"

        # Add the text to simplify
        prompt += f"\n{complex_text}"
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
        simplified = self._generate_text(prompt)

        result = {
            'original': complex_text,
            'simplified': simplified,
            'retrieved_pairs': retrieved
        }

        # Calculate metrics if reference is provided
        if reference_simple:
            result['metrics'] = self._calculate_metrics(simplified, reference_simple)

        return result

    def process_batch(self, batch_df: pd.DataFrame, complex_col: str, simple_col: str, k_neighbors: int) -> List[Dict]:
        """Process a batch of texts in parallel"""
        results = []
        for _, row in batch_df.iterrows():
            result = self.process_single(
                row[complex_col],  # Use parameter column names
                row[simple_col],  # Use parameter column names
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
        batches = [df[i:i + self.batch_size] for i in range(0, len(df), self.batch_size)]

        # Process batches in parallel
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [
                executor.submit(self.process_batch, batch, complex_col, simple_col, k_neighbors)
                for batch in batches
            ]

        # Process batches in parallel
        all_results = []
        metrics_sum = defaultdict(float)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [
                executor.submit(self.process_batch, batch, complex_col, simple_col, k_neighbors)
                for batch in batches
            ]

            for future in tqdm(futures, total=len(futures), desc="Processing batches"):
                batch_results = future.result()
                all_results.extend(batch_results)

                # Print results for each batch
                for result in batch_results:
                    print("\nOriginal:", result['original'])
                    print("\nSimplified:", result['simplified'])
                    print("\nReference:", result.get('reference_simple', 'No reference'))
                    if 'metrics' in result:
                        print("\nMetrics:", result['metrics'])
                    print("-" * 80)  # Separator line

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
        num_workers=5,
        use_t5=True,  # Use Llama instead of Gemini
        # Adjust based on your system
        api_key=API_KEY,
        api_url=GEMINI_URL
    )

    # Process CSV file in parallel
    ''' csv_results = generator.process_csv(
        csv_path="C://Users//abhis//Downloads//train0.5_en.csv",
        complex_col='input_text',
        simple_col='target_text'
    )'''
    complex_text = """Background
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
studies that may provide helpful data in the near future."""

    result = generator.process_single(
        complex_text=complex_text,
        reference_simple=""" Video games for schizophrenia
Review question
Are video games an eLective treatment (on their own or as an add-on) for improving the well-being and functioning of people with
schizophrenia or schizoaLective disorder?
Background
Schizophrenia is a severe mental illness that aLects people worldwide. People with schizophrenia oWen have a distorted view of reality -
perceiving things that are not present (hallucinations) and believing things that are not true (delusions). People with schizophrenia may
struggle to motivate themselves, experience anxiety and depression, and encounter cognitive symptoms, oWen struggling to stay focused
on day-to-day activities and becoming disorientated. Hallucinations and delusions are usually treated with antipsychotic medications,
whereas other symptoms can be diLicult to manage with medication alone.
Psychologicaltherapies are sometimes used alongside medication to help with some symptoms of schizophrenia, howeverthese therapies
can be complex and expensive. Video games are a relatively inexpensive, and, for many, engaging treatment. They have been suggested to
help improve the cognitive impairments such as lack of focus or poor memory that people with schizophrenia oWen experience. If eLective,
video games could provide a simple and relatively low-cost additional treatment for people with schizophrenia.
Searching
We searched for randomised controlled trials (a type of study in which participants are assigned to one of two or more treatment groups
using a random method) involving people with schizophrenia receiving either a video game intervention or other type of treatment such
as talking (cognitive) therapy or placebo (dummy treatment). We performed the searches in March 2017, August 2018, and August 2019.
Results
Seven trials met our inclusion criteria and provided useable data. Video game interventions were categorised into those that involved
movements of the body ('exergames') and those that did not ('non-exergames'). Non-exergame trials compared the video game
intervention to a form of "brain-training" therapy known as cognitive remediation. One trial compared exergames to standard care, and
another compared non-exergames with exergames. All interventions in the included trials were given in addition to standard care.
The currently available evidence suggests that non-exergames may not be as beneficial for cognitive functioning as cognitive remediation,
but there were no other clear diLerences between non-exergames and cognitive remediation for improving functioning in people with
schizophrenia. The more exercise-orientated video games may have some benefit compared to standard care for improving physical
fitness. We cannot draw any firm conclusions regarding the eLects of video games until higher-quality evidence is available"""
    )

    print("\nOriginal:", result['original'])
    print("\nSimplified:", result['simplified'])
    print("\nMetrics:", result['metrics'])

#print("\nAverage Metrics:", csv_results['metrics'])
