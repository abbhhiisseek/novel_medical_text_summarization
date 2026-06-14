from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import concurrent.futures
import os
import time


def process_link_and_pdf_from_info(info):
    """Process a link using pre-stored information instead of selenium elements"""
    index = info['index']
    title = info['title']
    href = info['href']

    # Create download directory path
    download_dir = os.path.abspath("pdfs")
    os.makedirs(download_dir, exist_ok=True)

    options = webdriver.ChromeOptions()
    options.add_argument('--headless')  # Comment out for debugging
    options.add_argument('--disable-gpu')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--window-size=1920,1080')

    # Add download preferences
    prefs = {
        "download.default_directory": download_dir,
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "plugins.always_open_pdf_externally": True,
        "safebrowsing.enabled": True
    }
    options.add_experimental_option("prefs", prefs)

    driver = webdriver.Chrome(options=options)

    try:
        print(f"\nProcessing {index}: {href}")

        # Create PDF filename
        safe_title = "".join(c if c.isalnum() else "_" for c in title)
        pdf_filename = f"{index:03d}_{safe_title}.pdf"
        pdf_path = os.path.join(download_dir, pdf_filename)

        # Delete existing file if present
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

        # Navigate to article page
        driver.get(href)
        WebDriverWait(driver, 10).until(
            lambda d: d.execute_script('return document.readyState') == 'complete'
        )

        # Step 1: Handle the dropdown trigger
        try:
            print(f"Looking for dropdown trigger in link {index}...")
            pdf_hyperlink = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "a.pulldown-menu-trigger"))
            )
            driver.execute_script("arguments[0].scrollIntoView(true);", pdf_hyperlink)
            time.sleep(2)
            driver.execute_script("arguments[0].click();", pdf_hyperlink)
            print(f"Clicked dropdown for link {index}")
        except Exception as e:
            print(f"Error with dropdown for link {index}: {str(e)}")
            raise

        # Step 2: Handle the ReadCube link
        try:
            print(f"Looking for ReadCube link in link {index}...")
            pdf_redirect_link = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".download.media.pdf-link-abstract.readcube-epdf-link"))
            )
            driver.execute_script("arguments[0].scrollIntoView(true);", pdf_redirect_link)
            time.sleep(2)
            driver.execute_script("arguments[0].click();", pdf_redirect_link)
            print(f"Clicked ReadCube for link {index}")
        except Exception as e:
            print(f"Error with ReadCube for link {index}: {str(e)}")
            raise

        # Step 3: Handle PDF viewer page
        try:
            print(f"Waiting for PDF viewer in link {index}...")
            time.sleep(5)

            # Try to switch to PDF viewer iframe if it exists
            iframes = driver.find_elements(By.TAG_NAME, "iframe")
            if iframes:
                print(f"Found {len(iframes)} iframes, trying to switch...")
                for iframe in iframes:
                    try:
                        driver.switch_to.frame(iframe)
                        print("Switched to iframe")
                        break
                    except:
                        continue

            # Look for download button with more selectors and longer wait
            print(f"Looking for download button in link {index}...")
            selectors = [
                "menu-button.download[role='button']",
                "button.download",
                ".download button",
                "button[data-tippy-content='Save PDF']",
                "span.text",
                "[aria-label='Download']",
                ".toolbar-item-download button",
                "button[title='Download PDF']",
                ".pdf-download",
                "[data-tippy-content='Download PDF']"
            ]

            download_button = None
            for selector in selectors:
                try:
                    print(f"Trying selector: {selector}")
                    download_button = WebDriverWait(driver, 3).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                    )
                    if download_button:
                        break
                except:
                    continue

            if download_button:
                print("Found download button, attempting click...")
                driver.execute_script("arguments[0].scrollIntoView(true);", download_button)
                time.sleep(1)
                try:
                    download_button.click()
                except:
                    driver.execute_script("arguments[0].click();", download_button)
                print(f"Clicked download for link {index}")
            else:
                raise Exception("Download button not found")

            # Wait for file to download with extended timeout
            timeout = 5
            start_time = time.time()
            while time.time() - start_time < timeout:
                if os.path.exists(pdf_path):
                    # Give it a moment to finish writing
                    time.sleep(2)
                    # Verify file size
                    file_size = os.path.getsize(pdf_path)
                    if file_size > 1024:  # More than 1KB
                        print(f"Successfully downloaded {pdf_filename} ({file_size} bytes)")
                        break
                time.sleep(1)
                remaining = int(timeout - (time.time() - start_time))
                if remaining % 1 == 0:
                    print(f"Waiting for download... {remaining} seconds remaining")

            if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) <= 1024:
                raise Exception(f"Download failed or file too small: {pdf_filename}")

            return {
                'index': index,
                'title': title,
                'article_url': href,
                'pdf_path': pdf_path,
                'file_size': file_size
            }

        except Exception as e:
            print(f"Error with PDF viewer for link {index}: {str(e)}")
            print(f"Current URL: {driver.current_url}")
            try:
                buttons = driver.find_elements(By.TAG_NAME, "button")
                print(f"Available buttons: {len(buttons)}")
                for button in buttons:
                    print(f"Button text: {button.text}, class: {button.get_attribute('class')}")
            except:
                pass
            raise

    except Exception as e:
        print(f"Error processing link {index}: {str(e)}")
        try:
            print(f"Current URL: {driver.current_url}")
        except:
            pass
        return None

    finally:
        try:
            driver.quit()
        except:
            pass


def access_reviews_and_pdfs(start_page=1, end_page=3):
    # Create download directory
    download_dir = os.path.abspath("pdfs")
    os.makedirs(download_dir, exist_ok=True)

    options = webdriver.ChromeOptions()
    options.add_argument('--headless')
    options.add_argument('--disable-gpu')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')

    main_driver = webdriver.Chrome(options=options)
    all_results = []
    current_page = 1

    try:
        # Load base URL
        base_url = "https://www.cochranelibrary.com/cdsr/reviews"
        print(f"Loading base URL: {base_url}")
        main_driver.get(base_url)

        # Wait for the page to load
        WebDriverWait(main_driver, 20).until(
            lambda d: d.execute_script('return document.readyState') == 'complete'
        )
        print("Base page loaded successfully.")
        time.sleep(2)

        # Navigate to start_page if it's not page 1
        max_retries = 3  # Number of retries per page
        while current_page < start_page:
            print(f"Navigating to page {current_page + 1}...")

            retry_count = 0
            while retry_count < max_retries:
                try:
                    # Wait for spinner to disappear with longer timeout
                    WebDriverWait(main_driver, 30).until(
                        EC.invisibility_of_element((By.CLASS_NAME, "spinner-container"))
                    )

                    # Click Next with longer wait time
                    next_button = WebDriverWait(main_driver, 30).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, "div.pagination-next-link a"))
                    )

                    # Scroll and wait before clicking
                    main_driver.execute_script("arguments[0].scrollIntoView(true);", next_button)
                    time.sleep(3)

                    # Click and wait for load
                    main_driver.execute_script("arguments[0].click();", next_button)

                    # Extended wait for page load
                    WebDriverWait(main_driver, 30).until(
                        lambda d: d.execute_script('return document.readyState') == 'complete'
                    )
                    time.sleep(5)  # Additional wait after page load

                    current_page += 1
                    print(f"Successfully reached page {current_page}")
                    break  # Success - exit retry loop

                except Exception as e:
                    retry_count += 1
                    print(f"Attempt {retry_count} failed for page {current_page + 1}: {str(e)}")
                    if retry_count < max_retries:
                        print("Waiting before retry...")
                        time.sleep(5)  # Wait before retry
                    else:
                        print(f"Failed to{current_page + 1} after {max_retries} attempts")
                        raise

        # Now continue with processing pages from start_page to end_page
        while current_page <= end_page:
            print(f"\nProcessing page {current_page}")

            # Get review links and store their information
            try:
                # Wait for spinner to disappear
                WebDriverWait(main_driver, 10).until(
                    EC.invisibility_of_element((By.CLASS_NAME, "spinner-container"))
                )
                print("Spinner disappeared.")

                # Get and store link information
                review_links = WebDriverWait(main_driver, 10).until(
                    EC.presence_of_all_elements_located((By.CSS_SELECTOR, ".result-title a"))
                )
                print(f"Found {len(review_links)} links on page {current_page}")

                # Store link information
                link_info = []
                for i, link in enumerate(review_links, start=((current_page - 1) * 25) + 1):
                    try:
                        link_info.append({
                            'index': i,
                            'title': link.text,
                            'href': link.get_attribute('href')
                        })
                    except Exception as e:
                        print(f"Error storing link {i} information: {str(e)}")

                # Process stored link information
                with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                    futures = []
                    for info in link_info:
                        future = executor.submit(process_link_and_pdf_from_info, info)
                        futures.append(future)
                        time.sleep(2)  # Rate limiting

                    # Collect results
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            result = future.result()
                            if result:
                                all_results.append(result)
                        except Exception as e:
                            print(f"Task failed: {str(e)}")

            except Exception as e:
                print(f"Error processing page {current_page}: {str(e)}")
                break

            # Navigate to next page if not on last page
            if current_page < end_page:
                try:
                    print(f"\nNavigating from page {current_page} to page {current_page + 1}...")
                    # Wait for spinner to disappear
                    WebDriverWait(main_driver, 10).until(
                        EC.invisibility_of_element((By.CLASS_NAME, "spinner-container"))
                    )
                    print("Spinner disappeared.")

                    # Locate and click the "Next" button
                    next_button = WebDriverWait(main_driver, 10).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, "div.pagination-next-link a"))
                    )
                    print("Next button found.")

                    # Scroll and click
                    main_driver.execute_script("arguments[0].scrollIntoView(true);", next_button)
                    time.sleep(1)
                    main_driver.execute_script("arguments[0].click();", next_button)
                    print(f"Clicked 'Next' to go to page {current_page + 1}.")

                    # Wait for next page to load
                    WebDriverWait(main_driver, 20).until(
                        lambda d: d.execute_script('return document.readyState') == 'complete'
                    )
                    time.sleep(2)
                    print(f"Current URL after navigation: {main_driver.current_url}")

                except Exception as e:
                    print(f"Error navigating to page {current_page + 1}: {str(e)}")
                    break

            current_page += 1

        return sorted(all_results, key=lambda x: x['index'])

    finally:
        main_driver.quit()


if __name__ == "__main__":
    # Configure page range
    start_page = 51
    end_page = 75  # Will process pages 1, 2, and 3

    results = access_reviews_and_pdfs(start_page, end_page)
    print("\nProcessing complete.")

    # Print summary
    print("\nDownload Summary:")
    for result in results:
        print(f"Index: {result['index']}")
        print(f"Title: {result['title']}")
        print(f"PDF: {result['pdf_path']}")
        print(f"Size: {result['file_size']} bytes")
        print("-" * 50)