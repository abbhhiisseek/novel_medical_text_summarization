import pdfplumber
from typing import Optional, List, Dict
import re
from pathlib import Path
import pandas as pd
from multiprocessing import Pool, cpu_count
from datetime import datetime
import logging
from tqdm import tqdm


class PDFTextExtractor:
    def __init__(self):
        """
        Initialize the PDF text extractor.
        """
        pass

    def _generate_keyword_variations(self, keyword: str) -> List[str]:
        """
        Generate different variations of the keyword to improve matching.
        """
        variations = [
            keyword
        ]
        return list(dict.fromkeys(variations))

    def _clean_text(self, text: str) -> str:
        """
        Clean text while preserving formatting and removing specific headers/footers.
        """
        # Define patterns to remove
        patterns_to_remove = [
            # Copyright and Cochrane general patterns
            r"Copyright © \d{4} The Cochrane Collaboration\. Published by John Wiley & Sons, Ltd\.",
            r"Cochrane Trusted evidence\. Informed decisions\.",
            r"Library Better health\.",
            r"Cochrane Database of Systematic Reviews",

            # Additional Cochrane headers
            r"Cochrane\s*$",  # Matches "Cochrane" at end of line
            r"Trusted evidence\.\s*$",
            r"Informed decisions\.\s*$",
            r"Library\s*$",

            # Review title pattern - matches "(Review)" followed by optional number
            r"\(Review\)\s*\d*\s*$",

            # Match title followed by (Review) and number
            r".*?\(Review\)\s*\d*\s*$"
        ]

        # Split into lines while preserving empty lines for paragraph breaks
        lines = text.splitlines()
        cleaned_lines = []

        # Track consecutive empty lines to preserve paragraph structure
        empty_line_count = 0

        for line in lines:
            # Skip lines matching any of the patterns
            skip_line = False
            for pattern in patterns_to_remove:
                if re.search(pattern, line.strip(), re.IGNORECASE):
                    skip_line = True
                    break

            if skip_line:
                continue

            cleaned_line = line.strip()
            if not cleaned_line:
                empty_line_count += 1
                # Keep maximum of one empty line for paragraph separation
                if empty_line_count <= 1:
                    cleaned_lines.append('')
            else:
                empty_line_count = 0
                # Preserve any legitimate indentation
                leading_spaces = len(line) - len(line.lstrip())
                cleaned_line = ' ' * leading_spaces + cleaned_line
                cleaned_lines.append(cleaned_line)

        # Remove any trailing empty lines
        while cleaned_lines and not cleaned_lines[-1]:
            cleaned_lines.pop()

        # Join lines and do final cleanup
        text = '\n'.join(cleaned_lines)

        # Remove any remaining instances of these phrases that might span multiple lines
        text = re.sub(r'\s*Copyright © \d{4} The Cochrane Collaboration\. Published by John Wiley & Sons, Ltd\.\s*', '',
                      text, flags=re.IGNORECASE)
        text = re.sub(r'\s*Cochrane Trusted evidence\. Informed decisions\.\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*Library Better health\.\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*Cochrane Database of Systematic Reviews\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*\(Review\)\s*\d*\s*', '', text, flags=re.IGNORECASE)

        # Clean up any multiple newlines that might have been created
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def _extract_page_text(self, page) -> str:
        """
        Extract text from a single page.
        """
        try:
            # Extract all words with their positions
            words = page.extract_words(
                keep_blank_chars=True,
                use_text_flow=True,
                horizontal_ltr=True
            )

            if not words:
                return ""

            # Group words by lines based on vertical position
            line_groups = {}
            for word in words:
                # Round the top position to group nearby lines
                line_key = round(word['top'] / 5) * 5
                if line_key not in line_groups:
                    line_groups[line_key] = []
                line_groups[line_key].append(word)

            # Sort lines by vertical position and reconstruct text
            sorted_lines = []
            for y_pos in sorted(line_groups.keys()):
                # Sort words in each line by horizontal position
                line_words = sorted(line_groups[y_pos], key=lambda w: w['x0'])
                line_text = ' '.join(word['text'] for word in line_words)
                sorted_lines.append(line_text)

            return '\n'.join(sorted_lines)

        except Exception as e:
            logging.warning(f"Error extracting text from page: {str(e)}")
            return ""

    def extract_text_from_keyword(
            self,
            pdf_path: str,
            keyword: str,
            max_pages: Optional[int] = None,
    ) -> Dict:
        """
        Extract text from a keyword to the end of the document.
        """
        result = {
            'pdf_path': pdf_path,
            'success': False,
            'abstract_text': '',
            'plain_language_text': '',
            'start_page': None,
            'end_page': None,
            'error': None,
            'keyword_matched': None,
            'extraction_timestamp': datetime.now().isoformat()
        }

        try:
            pdf_path = Path(pdf_path)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")

            with pdfplumber.open(pdf_path) as pdf:
                keyword_variations = self._generate_keyword_variations(keyword)
                pages_to_process = pdf.pages[:max_pages] if max_pages else pdf.pages
                total_pages = len(pages_to_process)

                extracted_text = []
                keyword_found = False

                for page_num, page in enumerate(pages_to_process, start=1):
                    current_text = self._extract_page_text(page)

                    if not keyword_found:
                        for variant in keyword_variations:
                            if variant in current_text:
                                text_parts = current_text.split(variant, 1)
                                if len(text_parts) > 1:
                                    extracted_text.append(text_parts[1])
                                    keyword_found = True
                                    result['start_page'] = page_num
                                    result['keyword_matched'] = variant
                                    break
                    else:
                        extracted_text.append(current_text)

                if keyword_found:
                    # Join all extracted text and clean it
                    full_text = self._clean_text('\n'.join(extracted_text))

                    # Split by plain language summary marker with more flexible matching
                    plain_lang_marker = "P L A I N   L A N G U A G E   S U M M A R Y"

                    # Use a more flexible regex pattern to match the marker
                    pattern = r"P\s+L\s+A\s+I\s+N\s+L\s+A\s+N\s+G\s+U\s+A\s+G\s+E\s+S\s+U\s+M\s+M\s+A\s+R\s+Y"
                    text_parts = re.split(pattern, full_text, flags=re.IGNORECASE)

                    if len(text_parts) > 1:
                        result['abstract_text'] = text_parts[0].strip()
                        result['plain_language_text'] = text_parts[1].strip()
                    else:
                        # If no split occurred, put all text in abstract_text
                        result['abstract_text'] = full_text.strip()

                    result.update({
                        'success': True,
                        'end_page': total_pages
                    })
                else:
                    result['error'] = f"Keyword '{keyword}' not found in the document"

        except Exception as e:
            result['error'] = f"Error processing PDF: {str(e)}"

        return result


def process_pdf(args) -> Dict:
    """
    Wrapper function for parallel processing of PDFs.
    """
    pdf_path, keyword, max_pages = args
    extractor = PDFTextExtractor()
    return extractor.extract_text_from_keyword(pdf_path, keyword, max_pages)


class ParallelPDFProcessor:
    def __init__(self):
        """
        Initialize the parallel PDF processor.
        """
        self.logger = self._setup_logger()

    @staticmethod
    def _setup_logger():
        """Set up logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(__name__)

    def get_pdf_paths(self, directory: str, recursive: bool = False) -> List[str]:
        """
        Get all PDF file paths from the specified directory.
        """
        directory_path = Path(directory)
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        if recursive:
            pattern = "**/*.pdf"
        else:
            pattern = "*.pdf"

        pdf_paths = [str(p) for p in directory_path.glob(pattern)]
        return pdf_paths

    def process_pdfs(
            self,
            input_path: str,
            keyword: str,
            output_csv: str,
            max_pages: Optional[int] = None,
            num_processes: Optional[int] = None,
            recursive: bool = False
    ) -> None:
        """
        Process PDFs from a directory or list and save results to CSV.
        """
        try:
            input_path = Path(input_path).resolve()
            self.logger.info(f"Processing input path: {input_path}")

            if not input_path.exists():
                raise FileNotFoundError(f"Path does not exist: {input_path}")

            if input_path.is_dir():
                self.logger.info(f"Searching for PDFs in directory: {input_path}")
                pdf_paths = self.get_pdf_paths(str(input_path), recursive)
                self.logger.info(f"Found {len(pdf_paths)} PDF files")
            elif input_path.is_file() and input_path.suffix.lower() in ['.txt', '.csv']:
                self.logger.info(f"Reading PDF paths from file: {input_path}")
                with open(input_path, 'r') as f:
                    pdf_paths = [line.strip() for line in f if line.strip()]
                self.logger.info(f"Found {len(pdf_paths)} PDF paths in file")
            else:
                raise ValueError(
                    f"Input path must be either a directory or a text/CSV file containing PDF paths. Got: {input_path}")

            if not pdf_paths:
                self.logger.error("No PDF paths found")
                return

            if num_processes is None:
                num_processes = min(cpu_count(), len(pdf_paths))

            self.logger.info(f"Processing {len(pdf_paths)} PDFs using {num_processes} processes")

            # Prepare arguments for parallel processing
            process_args = [
                (pdf_path, keyword, max_pages)
                for pdf_path in pdf_paths
            ]

            # Process PDFs in parallel with progress bar
            with Pool(num_processes) as pool:
                results = list(tqdm(
                    pool.imap(process_pdf, process_args),
                    total=len(pdf_paths),
                    desc="Processing PDFs"
                ))

            # Convert results to DataFrame and save to CSV
            df = pd.DataFrame(results)
            df.to_csv(output_csv, index=False)

            # Log summary statistics
            successful = df['success'].sum()
            total = len(df)
            self.logger.info(f"Processing complete: {successful}/{total} PDFs processed successfully")
            self.logger.info(f"Results saved to: {output_csv}")

        except Exception as e:
            self.logger.error(f"Error processing PDFs: {str(e)}")
            raise


if __name__ == "__main__":
    # Initialize the parallel processor
    processor = ParallelPDFProcessor()

    # Example: Process all PDFs in a directory
    processor.process_pdfs(
        input_path="C://Users//abhis//PycharmProjects//imagej//pdfs",
        keyword="A B S T R A C T",
        output_csv="extracted_texts.csv",
        recursive=True
    )