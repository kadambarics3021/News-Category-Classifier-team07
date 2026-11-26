import pandas as ma
from pathlib import Path
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer

EXPECTED_COLUMNS = ["title", "summary", "body", "category", "source_key", "published_date"]

def validate_columns(data):
    """
    Check whether the CSV has all the expected columns.
    """
    if data.columns.duplicated().any():
        raise ValueError("Duplicate columns found in the dataset.")
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in data.columns]
    unexpected_columns = [col for col in data.columns if col not in EXPECTED_COLUMNS]
    print("\nColumn Validation:")
    print("Missing columns:", missing_columns)
    print("Unexpected columns:", unexpected_columns)

    if missing_columns:
        raise ValueError("Required columns are missing!")

    return True



def load_news(path):
    """
    Load Malayalam news articles from a CSV file.
    """
    data = ma.read_csv(path, encoding="utf-8")
    validate_columns(data)

    print("\nDataset Information:")
    print("dataset Dimensions:", data.shape)
    print("Columns Names:", data.columns.tolist())
    print("\nData Types:")
    print(data.dtypes)
    print("\nMissing Values:")
    print(data.isnull().sum())

    dates = data["published_date"].dropna()
    valid_dates = ma.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    invalid_dates = valid_dates.isna().sum()
    print(f"Date Validation:")
    print("Valid dates:", valid_dates.notna().sum())
    print("Invalid dates:", invalid_dates)
    print("Missing dates:", data["published_date"].isnull().sum())

    if invalid_dates > 0:
        print("Warning: Invalid publication dates found!")
    return data

def clean_news(data):
    """
    Validate important fields and clean the news dataset.
    """
    data = data.copy()

    # Remove rows with missing or empty important fields
    important_columns = ["title", "body", "category"]

    for col in important_columns:
        data[col] = data[col].fillna("")
        data[col] = data[col].str.strip()

    valid_rows = data[
        (data["title"] != "") &
        (data["body"] != "") &
        (data["category"] != "")
    ]

    invalid_count = len(data) - len(valid_rows)

    # Remove duplicate articles
    cleaned_data = valid_rows.drop_duplicates(
        subset=["title", "body"]
    ).copy()

    duplicate_count = len(valid_rows) - len(cleaned_data)

    # Fill missing publication dates
    cleaned_data["published_date"] = cleaned_data["published_date"].fillna("Unknown")

    print("\nCleaning Results:")
    print("Original rows:", len(data))
    print("Invalid rows:", invalid_count)
    print("Duplicate rows removed:", duplicate_count)
    print("Valid rows retained:", len(cleaned_data))

    return cleaned_data  

def save_cleaned_news(cleaned_data, original_data):
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "clean_kerala_news.csv"
    cleaned_data.to_csv(output_file, index=False, encoding="utf-8")
    important_columns = ["title", "body", "category"]
    check_data = original_data.copy()

    for col in important_columns:
        check_data[col] = check_data[col].fillna("").str.strip()

    valid_rows = check_data[
        (check_data["title"] != "") &
        (check_data["body"] != "") &
        (check_data["category"] != "")
    ]    

    invalid_count = len(check_data) - len(valid_rows)
    duplicate_count = len(valid_rows) - len(valid_rows.drop_duplicates(
        subset=["title", "body"]
    ))
    audit_file = output_dir / "news_ingestion_audit.log"
    with open(audit_file, "a", encoding="utf-8") as log:
        log.write("\n--------NEWS INGESTION AUDIT--------\n")
        log.write(f"Date and time: {datetime.now()}\n")
        log.write(f"Total articles in before cleaning: {len(original_data)}\n")
        log.write(f"Valid articles before duplicate removal: {len(valid_rows)}\n")
        log.write(f"Invalid articles removed: {invalid_count}\n")
        log.write(f"Duplicate articles removed: {duplicate_count}\n")
        log.write(f"Total articles after cleaning: {len(cleaned_data)}\n")
        log.write(f"Missing values before cleaning: {original_data.isnull().sum().to_string()}\n")
        log.write(f"Missing values after cleaning: {cleaned_data.isnull().sum().to_string()}\n")

    print("Cleaned dataset saved successfully!")
    print("Audit log saved successfully!")    

class MalayalamNewsProfiler:
    def __init__(self, path):
        self.path = path
        self.data = None
        self.centroids = None

    def load_from_csv(self):
        self.data = ma.read_csv(self.path, encoding="utf-8")
        return self .data
        




if __name__ == "__main__":
    news = load_news("data/raw/kerala_malayalam_news_supervised.csv")
    cleaned_news = clean_news(news)
    save_cleaned_news(cleaned_news, news)
    print("Loaded news articles:", len(news))
    print("Cleaned news articles:", len(cleaned_news))
    print("Missing values after cleaning:", cleaned_news.isnull().sum())
    print("Missing dates row:")
    print(news[news["published_date"].isnull()])
    profiler = MalayalamNewsProfiler("data/raw/kerala_malayalam_news_supervised.csv")
    loaded_data = profiler.load_from_csv()
    print("Profiler loaded articles:", len(loaded_data))