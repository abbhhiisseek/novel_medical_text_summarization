from typing import List

class SimplificationMetrics:
    """Metrics for text simplification"""

    @staticmethod
    def calculate_flesch_kincaid(text: str) -> float:
        """Calculate Flesch-Kincaid Grade Level using existing tokenizer"""
        sentences = text.split('.')
        words = text.split()

        # Count syllables (simple approximation)
        def count_syllables(word):
            word = word.lower()
            count = 0
            vowels = "aeiouy"
            if not word: return 0
            if word[0] in vowels: count += 1
            for index in range(1, len(word)):
                if word[index] in vowels and word[index - 1] not in vowels:
                    count += 1
            if word.endswith('e'): count -= 1
            if count == 0: count += 1
            return count

        syllables = sum(count_syllables(word) for word in words)

        try:
            score = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
            return round(score, 2)
        except:
            return 0.0

    @staticmethod
    def calculate_sari(orig: str, simp: str, refs: List[str]) -> float:
        """Calculate SARI score"""

        def get_ngrams(text, n=4):
            words = text.lower().split()
            ngrams = set()
            for i in range(len(words) - n + 1):
                ngrams.add(' '.join(words[i:i + n]))
            return ngrams

        def compute_precision(a, b):
            if not a: return 0.0
            return len(a & b) / len(a)

        def compute_recall(a, b):
            if not b: return 0.0
            return len(a & b) / len(b)

        # Get n-grams
        orig_ngrams = get_ngrams(orig)
        simp_ngrams = get_ngrams(simp)
        refs_ngrams = [get_ngrams(ref) for ref in refs]

        # Compute add score
        add_score = 0
        for ref_ngrams in refs_ngrams:
            add_precision = compute_precision(simp_ngrams - orig_ngrams, ref_ngrams - orig_ngrams)
            add_recall = compute_recall(simp_ngrams - orig_ngrams, ref_ngrams - orig_ngrams)
            if add_precision + add_recall > 0:
                add_score += (add_precision + add_recall) / 2
        add_score /= len(refs_ngrams)

        # Compute keep score
        keep_score = 0
        for ref_ngrams in refs_ngrams:
            keep_precision = compute_precision(simp_ngrams & orig_ngrams, ref_ngrams & orig_ngrams)
            keep_recall = compute_recall(simp_ngrams & orig_ngrams, ref_ngrams & orig_ngrams)
            if keep_precision + keep_recall > 0:
                keep_score += (keep_precision + keep_recall) / 2
        keep_score /= len(refs_ngrams)

        # Final SARI score
        return round((add_score + keep_score) * 50, 2)  # Multiply by 50 to get percentage