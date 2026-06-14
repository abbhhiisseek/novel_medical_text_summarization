from Bio import Entrez
import time
import json
import os
import aiohttp
import asyncio
import logging
from datetime import datetime
from typing import Optional, Dict, List
from aiofiles import open as aopen
from aiohttp import ClientSession
from bs4 import BeautifulSoup
import xml.etree.ElementTree as ET
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pubmed_download.log'),
        logging.StreamHandler()
    ]
)


class AsyncPubMedDownloader:
    def __init__(self, email: str, api_key: Optional[str] = None,
                 batch_size: int = 100, max_articles: Optional[int] = None,
                 concurrent_requests: int = 3, output_format: str = 'json',
                 start_page: int = 1, end_page: Optional[int] = None,
                 sort_by: str = 'date'):
        """
        Initialize the async PubMed downloader
        :param email: Your email address (required by NCBI)
        :param api_key: Your NCBI API key (optional, increases rate limits)
        :param batch_size: Number of articles to fetch per batch
        :param max_articles: Maximum number of articles to process
        :param concurrent_requests: Number of concurrent API requests
        :param output_format: Format for full text ('json', 'text', or 'xml')
        :param start_page: Starting page number (default: 1)
        :param end_page: Ending page number (optional)
        :param sort_by: Sort results by ('date', 'journal', 'author', default: 'date')
        """
        self.email = email
        self.api_key = api_key
        self.output_format = output_format
        self.start_page = start_page
        self.end_page = end_page
        self.sort_by = sort_by
        Entrez.email = email
        if api_key:
            Entrez.api_key = api_key

        self.batch_size = batch_size
        self.max_articles = max_articles
        self.concurrent_requests = concurrent_requests
        self.base_dir = "pubmed_articles"
        self.semaphore = asyncio.Semaphore(concurrent_requests)
        self.create_directories()

    def create_directories(self):
        """Create necessary directories for storing downloads"""
        directories = [
            self.base_dir,
            f"{self.base_dir}/abstracts",
            f"{self.base_dir}/full_texts",
            f"{self.base_dir}/metadata"
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

    def extract_text_from_xml(self, xml_content: str) -> Dict:
        """
        Extract readable text content from PMC XML
        Returns a structured dictionary with article sections
        """
        try:
            soup = BeautifulSoup(xml_content, 'lxml-xml')

            # Initialize structure
            article_content = {
                'title': '',
                'abstract': '',
                'sections': [],
                'references': []
            }

            # Get title
            title_elem = soup.find('article-title')
            if title_elem:
                article_content['title'] = title_elem.get_text(strip=True)

            # Get abstract
            abstract_elem = soup.find('abstract')
            if abstract_elem:
                article_content['abstract'] = abstract_elem.get_text(strip=True)

            # Get main body sections
            body = soup.find('body')
            if body:
                for section in body.find_all('sec'):
                    section_content = {
                        'title': '',
                        'content': []
                    }

                    # Get section title
                    title = section.find('title')
                    if title:
                        section_content['title'] = title.get_text(strip=True)

                    # Get paragraphs
                    for p in section.find_all('p'):
                        text = p.get_text(strip=True)
                        if text:
                            section_content['content'].append(text)

                    article_content['sections'].append(section_content)

            # Get references
            ref_list = soup.find('ref-list')
            if ref_list:
                for ref in ref_list.find_all('ref'):
                    ref_content = ref.get_text(strip=True)
                    if ref_content:
                        article_content['references'].append(ref_content)

            return article_content

        except Exception as e:
            logging.error(f"Error parsing XML content: {str(e)}")
            return None

    def convert_to_plain_text(self, article_content: Dict) -> str:
        """
        Convert structured article content to plain text
        """
        text_parts = []

        # Add title
        if article_content['title']:
            text_parts.append(f"TITLE:\n{article_content['title']}\n\n")

        # Add abstract
        if article_content['abstract']:
            text_parts.append(f"ABSTRACT:\n{article_content['abstract']}\n\n")

        # Add sections
        text_parts.append("MAIN TEXT:\n")
        for section in article_content['sections']:
            if section['title']:
                text_parts.append(f"\n{section['title'].upper()}:\n")
            for paragraph in section['content']:
                text_parts.append(f"{paragraph}\n")

        # Add references
        if article_content['references']:
            text_parts.append("\nREFERENCES:\n")
            for i, ref in enumerate(article_content['references'], 1):
                text_parts.append(f"[{i}] {ref}\n")

        return "\n".join(text_parts)

    async def fetch_and_process_full_text(self, pmc_id: str, session: ClientSession) -> Optional[Dict]:
        """
        Fetch and process full text content from PMC
        """
        async with self.semaphore:
            try:
                # First try OA API
                oa_url = f"https://www.ncbi.nlm.nih.gov/pmc/oai/oai.cgi?verb=GetRecord&identifier=oai:pubmedcentral.nih.gov:{pmc_id}&metadataPrefix=pmc"
                async with session.get(oa_url) as response:
                    if response.status == 200:
                        xml_content = await response.text()
                    else:
                        # If OA API fails, try efetch
                        handle = await asyncio.to_thread(
                            Entrez.efetch,
                            db="pmc",
                            id=pmc_id,
                            rettype="xml",
                            retmode="xml"
                        )
                        content = await asyncio.to_thread(handle.read)
                        handle.close()
                        xml_content = content.decode('utf-8') if isinstance(content, bytes) else content

                    # Process the XML content
                    article_content = self.extract_text_from_xml(xml_content)

                    if article_content:
                        if self.output_format == 'text':
                            return {'content': self.convert_to_plain_text(article_content)}
                        elif self.output_format == 'json':
                            return article_content
                        else:  # xml
                            return {'content': xml_content}

                return None

            except Exception as e:
                logging.error(f"Error processing full text for PMC{pmc_id}: {str(e)}")
                return None

    async def search_pubmed(self, query: str) -> Dict:
        """
        Search PubMed with the given query
        """
        try:
            # Calculate start and max results based on pages
            start = (self.start_page - 1) * self.batch_size

            # Add sorting parameter to query
            sort_param = ""
            if self.sort_by == 'date':
                sort_param = " AND 1800:2100[dp]"  # Add date range to enable date sorting

            # Perform initial search to get total count
            handle = await asyncio.to_thread(
                Entrez.esearch,
                db="pubmed",
                term=query + sort_param,
                usehistory="y",
                retmax=0,
                sort=self.sort_by if self.sort_by in ['pub_date', 'journal', 'author'] else 'pub_date'
            )
            result = await asyncio.to_thread(Entrez.read, handle)
            handle.close()

            total_count = int(result['Count'])

            # Calculate end position based on end_page or max_articles
            if self.end_page:
                end_pos = min(self.end_page * self.batch_size, total_count)
            else:
                end_pos = total_count

            if self.max_articles:
                end_pos = min(end_pos, start + self.max_articles)

            # Adjust count to reflect page range
            count = end_pos - start

            logging.info(f"Downloading articles from page {self.start_page} to {end_pos // self.batch_size} " +
                         f"(articles {start + 1} to {end_pos} out of {total_count})")

            return {
                'count': count,
                'total_count': total_count,
                'start': start,
                'webenv': result['WebEnv'],
                'query_key': result['QueryKey']
            }
        except Exception as e:
            logging.error(f"Error in search_pubmed: {str(e)}")
            raise

    async def fetch_batch(self, webenv: str, query_key: str, retstart: int) -> List:
        """
        Fetch a batch of article details
        """
        async with self.semaphore:
            try:
                handle = await asyncio.to_thread(
                    Entrez.efetch,
                    db="pubmed",
                    retstart=retstart,
                    retmax=self.batch_size,
                    webenv=webenv,
                    query_key=query_key,
                    rettype="medline",
                    retmode="xml"
                )
                results = await asyncio.to_thread(Entrez.read, handle)
                handle.close()
                return results['PubmedArticle']
            except Exception as e:
                logging.error(f"Error fetching batch at position {retstart}: {str(e)}")
                return []

    async def get_pmc_id(self, pmid: str) -> Optional[str]:
        """
        Get PMC ID for a given PMID if available
        """
        async with self.semaphore:
            try:
                handle = await asyncio.to_thread(
                    Entrez.elink,
                    dbfrom="pubmed",
                    db="pmc",
                    id=pmid
                )
                result = await asyncio.to_thread(Entrez.read, handle)
                handle.close()

                if result[0].get('LinkSetDb') and result[0]['LinkSetDb']:
                    return result[0]['LinkSetDb'][0]['Link'][0]['Id']
                return None
            except Exception as e:
                logging.error(f"Error getting PMC ID for {pmid}: {str(e)}")
                return None

    async def save_article(self, article: Dict, directory: str, filename: str):
        """Save article content to file asynchronously"""
        async with aopen(os.path.join(directory, filename), 'w', encoding='utf-8') as f:
            await f.write(json.dumps(article, ensure_ascii=False, indent=2))

    async def process_article(self, article: Dict, session: ClientSession):
        """Process a single article"""
        try:
            pmid = article['MedlineCitation']['PMID']

            # Prepare metadata
            metadata = {
                'pmid': pmid,
                'title': article['MedlineCitation']['Article']['ArticleTitle'],
                'journal': article['MedlineCitation']['Article']['Journal']['Title'],
                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

            # Save abstract
            if 'Abstract' in article['MedlineCitation']['Article']:
                abstract = article['MedlineCitation']['Article']['Abstract']['AbstractText']
                await self.save_article(
                    {'pmid': pmid, 'abstract': abstract},
                    f"{self.base_dir}/abstracts",
                    f"{pmid}_abstract.json"
                )
                metadata['has_abstract'] = True
            else:
                metadata['has_abstract'] = False

            # Get and save full text
            pmc_id = await self.get_pmc_id(pmid)
            if pmc_id:
                full_text_content = await self.fetch_and_process_full_text(pmc_id, session)
                if full_text_content:
                    # Determine file extension based on format
                    ext = '.json' if self.output_format == 'json' else '.txt' if self.output_format == 'text' else '.xml'

                    await self.save_article(
                        {'pmid': pmid, 'pmc_id': pmc_id, **full_text_content},
                        f"{self.base_dir}/full_texts",
                        f"{pmid}_full_text{ext}"
                    )
                    metadata['pmc_id'] = pmc_id
                    metadata['has_full_text'] = True
                else:
                    metadata['has_full_text'] = False
            else:
                metadata['has_full_text'] = False

            # Save metadata
            await self.save_article(
                metadata,
                f"{self.base_dir}/metadata",
                f"{pmid}_metadata.json"
            )

            logging.info(f"Processed article {pmid}")

        except Exception as e:
            logging.error(f"Error processing article: {str(e)}")

    async def process_batch(self, articles: List, session: ClientSession):
        """Process a batch of articles concurrently"""
        tasks = [self.process_article(article, session) for article in articles]
        await asyncio.gather(*tasks)

    async def download_articles(self, query: str):
        """
        Main method to download articles based on the search query
        """
        logging.info(f"Starting download with query: {query}")
        logging.info(f"Sorting by: {self.sort_by}")
        logging.info(f"Page range: {self.start_page} to {self.end_page if self.end_page else 'end'}")

        # Initial search
        search_results = await self.search_pubmed(query)
        total_count = search_results['count']
        start = search_results['start']
        webenv = search_results['webenv']
        query_key = search_results['query_key']

        async with aiohttp.ClientSession() as session:
            # Create tasks for each batch within the specified range
            batch_starts = range(start, start + total_count, self.batch_size)
            batches = []

            for batch_start in batch_starts:
                # Fetch batch
                articles = await self.fetch_batch(webenv, query_key, batch_start)
                if articles:
                    # Sort articles by publication date if requested
                    if self.sort_by == 'date':
                        articles.sort(
                            key=lambda x: x['MedlineCitation']['Article']['Journal']['JournalIssue']['PubDate'].get(
                                'Year', '0000'),
                            reverse=True
                        )
                    batches.append(self.process_batch(articles, session))

                # Sleep briefly to respect rate limits
                await asyncio.sleep(0.5)

            # Process all batches
            await asyncio.gather(*batches)


async def main():
    # Your search query
    SEARCH_QUERY = """("plain language summa*"[Title/Abstract] OR "plain-language summa*"[Title/Abstract] OR 
    "lay summa*"[Title/Abstract] OR "plain English summa*"[Title/Abstract] OR
    "non-technical summa*"[Title/Abstract] OR "non technical summa*"[Title/Abstract] OR 
    "nontechnical summa*"[Title/Abstract] OR "summa* for layperson*"[Title/Abstract] OR 
    "systematic review* summa*"[Title/Abstract] OR "evidence summa*"[Title/Abstract] OR 
    "non-technical summa*"[Title/Abstract] OR "lay abstract*"[Title/Abstract] OR 
    "plain language abstract*"[Title/Abstract]OR "plain-language abstract*"[Title/Abstract] OR 
    "infographic*"[Title/Abstract]) AND ("quality"[Title/Abstract] OR "standard*"[Title/Abstract] OR 
    "comparison"[Title/Abstract] OR "effective"[Title/Abstract] OR "evaluation"[Title/Abstract] OR 
    "critical review"[Title/Abstract] OR "development"[Title/Abstract] OR "user testing"[Title/Abstract])"""

    # Initialize downloader with all configuration options
    downloader = AsyncPubMedDownloader(
        email="abbhhiisseek@gmail.com",  # Replace with your email
        api_key="ee9028478d7eaac29fd9c44cbeaddde9cb09",  # Optional: Add your NCBI API key
        batch_size=100,  # Number of articles per batch/page
        max_articles=150,  # Maximum number of articles to process
        concurrent_requests=3,  # Number of concurrent API requests
        output_format='jon',  # Output format: 'json', 'text', or 'xml'
        start_page=1,  # Start downloading from page 1
        end_page=10,  # Stop at page 5
        sort_by='date'  # Sort by publication date
    )

    try:
        # Start download with timing
        start_time = time.time()

        # Run the download
        await downloader.download_articles(SEARCH_QUERY)

        # Calculate and log execution time
        end_time = time.time()
        duration = end_time - start_time
        logging.info(f"Download completed in {duration:.2f} seconds")

    except Exception as e:
        logging.error(f"Error in main execution: {str(e)}")
        raise


if __name__ == "__main__":
    # Set up logging configuration
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('pubmed_download.log'),
            logging.StreamHandler()
        ]
    )

    # Run the async main function
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Download interrupted by user")
    except Exception as e:
        logging.error(f"Fatal error: {str(e)}")
    finally:
        logging.info("Program finished")