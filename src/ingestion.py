import csv
import pandas as ma
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import re

MIN_TEXT_LENGTHS = {"title": 2, "category": 2, "body": 20}


def read_news_records(path):
    """
    Summary:
        Read news articles line by line and validate required text fields.

    Args:
        path (str): Path to the raw news CSV file.

    Returns:
        tuple: A list of valid article dictionaries and a list of rejected
               article dictionaries with their line numbers and reasons.

    Raises:
        FileNotFoundError: If the input CSV file does not exist.
        RuntimeError: If the file cannot be read or parsed.
        ValueError: If required CSV headers are missing.
    """
    valid_records = []
    rejected_records = []

    try:
        with open(path, "rb") as csv_file:

            physical_line_numbers = []
            def decoded_lines():
                for line_number, raw_line in enumerate(csv_file, start=1):
                    try:
                        decoded = raw_line.decode("utf-8", errors="strict")
                    except UnicodeDecodeError as error:
                        rejected_records.append({
                            "line_number": line_number,
                            "reason": f"Invalid UTF-8 encoding: {error}",
                            "record": {}
                        })
                        continue  
                    physical_line_numbers.append(line_number)  
                    yield decoded

            reader = csv.DictReader(decoded_lines())

            if not reader.fieldnames:
                raise ValueError("CSV file is empty or has no header.")

            required_columns = ["title", "category", "body", "source_key"]
            missing_columns = [
                column for column in required_columns
                if column not in reader.fieldnames
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns: {missing_columns}"
                )

            previous_line_num = reader.line_num

            for row in reader:
                line_number = physical_line_numbers[previous_line_num]
                previous_line_num = reader.line_num
                try:
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError("Truncated or extra CSV fields found.")

                    if any("\ufffd" in str(value) for value in row.values() if value is not None):
                        raise ValueError("Replacement character found in source text.")
                    
                    for column in ["title", "category", "body", "source_key"]:
                        value = row.get(column, "")

                        if value is None or len(value.strip()) < MIN_TEXT_LENGTHS.get(column, 1):
                            raise ValueError(
                                f"Column '{column}' is too short."
                            )
                            
                    row["_line_number"] = line_number
                    valid_records.append(row)

                except (ValueError, KeyError) as error:
                    rejected_records.append({
                        "line_number": line_number,
                        "reason": str(error),
                        "record": row
                    })

    except FileNotFoundError:
        raise
    except (OSError, csv.Error) as error:
        raise RuntimeError(
            f"Unable to read or parse the news CSV: {error}"
        ) from error

    return valid_records, rejected_records

def export_curated_news(valid_records, rejected_records, output_dir="data/processed"):
    """
    Summary:
        Remove duplicate articles, export unique records, and create an audit log.

    Args:
        valid_records (list): Valid article dictionaries from Q1.
        rejected_records (list): Rejected article dictionaries from Q1.

    Returns:
        tuple: The cleaned CSV path and the audit log path.

    Raises:
        OSError: If the output files cannot be written.
        RuntimeError: If the exported CSV is missing or empty.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_file= output_dir / "clean_kerala_news.csv"
    audit_file = output_dir / "news_ingestion_audit.log"

    unique_records = []
    duplicate_records = []
    seen_articles = set()

    for record in valid_records:
        article_key = (
            record["title"].strip(),
            record["body"].strip()
        )

        if article_key in seen_articles:
            duplicate_records.append({
                "line_number": record["_line_number"],
                "reason": "Duplicate article: matching title and body.",
                "record": record
            })
        else:
            seen_articles.add(article_key)
            unique_records.append(record)

    # Combine invalid and duplicate records for the audit.
    all_rejected = rejected_records + duplicate_records

    fieldnames = [
        "source_key",
        "published_date",
        "title",
        "summary",
        "body",
        "category"
    ]

    try:
        # Export unique articles.
        with open(clean_file, "w", encoding="utf-8-sig", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )
            writer.writeheader()

            for record in unique_records:
                writer.writerow(record)

        # Write a fresh audit log for this execution.
        with open(audit_file, "w", encoding="utf-8") as log:
            log.write("========== NEWS INGESTION AUDIT ==========\n")
            log.write("Line numbers refer to the starting physical line of each CSV record.\n" "Multiline records are identified by their first line.\n")
            log.write(f"Total raw records: {len(valid_records) + len(rejected_records)}\n")
            log.write(f"Valid records before duplicate removal: {len(valid_records)}\n")
            log.write(f"Duplicate records: {len(duplicate_records)}\n")
            log.write(f"Invalid records: {len(rejected_records)}\n")
            log.write(f"Unique records exported: {len(unique_records)}\n")
            log.write(f"Total rejected records: {len(all_rejected)}\n")
            log.write("\n========== REJECTED RECORD DETAILS ==========\n")

            for item in all_rejected:
                record = item.get("record", {})

                source_key = record.get("source_key", "Unavailable")
                title = record.get("title", "Unavailable")

                log.write(
                    f"Line: {item['line_number']}\n" f"Source Key: {source_key}\n" f"Title: {title}\n"
                    f"Reason: {item['reason']}\n" f"{'-' * 50}\n")
                

        # Verify that the output exists and contains data.
        if not clean_file.exists() or clean_file.stat().st_size == 0:
            raise RuntimeError("Cleaned CSV was not created correctly.")

        # Verify that every raw record is accounted for.
        raw_count = len(valid_records) + len(rejected_records)

        assert len(unique_records) + len(all_rejected) == raw_count, (
            "Record count mismatch after curation."
        )

    except (OSError, csv.Error) as error:
        raise OSError(f"Failed to export curated news: {error}") from error

    print("\nQ2 Export Results:")
    print("Raw records:", raw_count)
    print("Unique articles exported:", len(unique_records))
    print("Duplicate articles:", len(duplicate_records))
    print("Invalid articles:", len(rejected_records))
    print("Cleaned CSV:", clean_file)
    print("Audit log:", audit_file)

    return clean_file, audit_file

def malayalam_tokenizer(text):
    """Extract complete Malayalam words from text."""
    return re.findall(r'[\u0D00-\u0D7F]+', text)

class MalayalamNewsProfiler:
    """
    Summary:
        Profile Malayalam news articles using TF-IDF category centroids.

    Attributes:
        __path: path to th enew CSV file.
        __data: Loaded news dataset.
        __centroids: TF-IDf centroid vectors by category.
    
    """
    def __init__(self, path):
        """
        Summary:
            Initialize the Malayalam news profiler.

        Args:
            path (str): Path to the news CSV file.

        Returns:
            None.
        """
        self.__path = path
        self.__data = None
        self.__centroids = None

    def load_from_csv(self):
        """
        Summary:
            Load news articles from the configured CSV file.
            
        Args:
            None.
        
        Returns:
            Dataframe: A copy of the loaded news dataset.
                        
        Raises:
            RuntimeError: If the CSV file cannot be loaded.
        """
        try:
            self.__data = ma.read_csv(self.__path, encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise RuntimeError(f"Failed to load CSV: {error}") from error

        return self.__data.copy()

    def compute_tfidf_centroids(self, min_df=10):
        """
        Summary:
            Compute average TF-IDF vectors for each news category.
        
        Args:
            min_df (int): Minimum document frequency for TF-IDF terms.

        Returns:
            dict: Contains:
                - centroids: Dictionary mapping category names to TF-IDF centroid arrays.
                - vocabulary: NumPy array of feature names in TF-IDF column order.
                
        Raises:
            ValueError: If min_df is less than 1.
            RuntimeError: If dataset has not been loaded.        
        """
        if min_df < 1:
            raise ValueError("min_df must be at least 1.")

        if self.__data is None:
            raise RuntimeError("Load data before computing centroids.")

        vectorizer = TfidfVectorizer(tokenizer=malayalam_tokenizer, token_pattern=None, min_df=min_df)
        matrix = vectorizer.fit_transform(self.__data["body"].fillna(""))

        self.__centroids = {
            category: matrix[indices].mean(axis=0).A1
            for category, indices in self.__data.groupby("category").indices.items()
        }

        vocabulary = vectorizer.get_feature_names_out()

        return {"centroids": {key: value.copy() for key, value in self.__centroids.items()}, "vocabulary": vocabulary.copy()}

    def summary_report(self):
        """
        Summary:
            generate a report of the news profiling results.
            
        Args:
            None.
            
        Returns:
            str: A summary of article and category counts.

        Raises:
            RuntimeError: If data is not loaded or centroids have not been computed.
        """
        if self.__data is None or self.__centroids is None:
            raise RuntimeError("Load data and compute centroids first.")

        return (
            f"Total articles: {len(self.__data)}\n"
            f"Total categories: {len(self.__centroids)}\n"
            f"Categories: {list(self.__centroids.keys())}"
        )
        


if __name__ == "__main__":
    raw_path = "data/raw/kerala_malayalam_news_supervised.csv"

    valid, rejected = read_news_records(raw_path)

    print("\nQ1 Validation Results:")
    print("Valid records:", len(valid))
    print("Rejected records:", len(rejected))

    clean_file, audit_file = export_curated_news(valid, rejected)

    profiler = MalayalamNewsProfiler(clean_file)
    profiler.load_from_csv()
    profiler.compute_tfidf_centroids(min_df=10)

    print("\nQ3 Profiler Results:")
    print(profiler.summary_report())
    