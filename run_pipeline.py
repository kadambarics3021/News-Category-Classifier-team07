
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd

from src.ingestion import (
    read_recs,
    processed_news,
    MalayalamNewsProfiler,
    malayalam_tokenizer
)
from src.visualizer import (
    plotkp,
    plot_wordcount_boxplot,
    plot_jaccard_heatmap,
    daily_trend,
    plot_correlation_and_category_distribution,
    dashboard
)
from src.analyzer import (
    analyze_high_idf_tokens,
    rank_category_keywords
)

def main():
    parser = argparse.ArgumentParser(description="Kerala Malayalam News Category Classifier")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--report-dir", default="reports")
    args = parser.parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\n==========================================")
    print(" KERALA MALAYALAM NEWS ANALYSIS PIPELINE")
    print("==========================================")
    print("\n--- Q1: DATA VALIDATION ---")
    valid, rejected = read_recs(input_path)
    print("Valid records:", len(valid))
    print("Rejected records:", len(rejected))

    print("\n--- Q2: DATA CLEANING ---")
    clean_file, audit_file = processed_news(valid, rejected, output_dir=output_dir)
    print("Cleaned dataset:", clean_file)
    print("Audit log:", audit_file)

    print("\n--- Q3: TF-IDF PROFILING ---")
    profiler = MalayalamNewsProfiler(clean_file)
    profiler.load_csv()
    centroid_result = profiler.tfidf_centroids(min_df=10)
    print(profiler.summary_report())
    print("Vocabulary size:", len(centroid_result["vocabulary"]))

    news_data = pd.read_csv(clean_file, encoding="utf-8-sig")
    news_data["word_count"] = news_data["body"].fillna("").apply(lambda text: len(malayalam_tokenizer(text)))

    print("\n--- ANALYZER EXECUTION ---")
    analysis_result = analyze_high_idf_tokens(news_data)
    print("Missing Jaccard values:", analysis_result["jaccard_similarity"].isna().sum().sum())
    keyword_result = rank_category_keywords(centroid_result)
    print("Jaccard matrix shape:", analysis_result["jaccard_similarity"].shape)
    print("\nTop category keywords:")
    print(keyword_result["top_keywords"].head())

    print("\n--- ZIPF'S LAW ---")
    word_counts = Counter()
    for article in news_data["body"].fillna(""):
        word_counts.update(malayalam_tokenizer(article))
    plotkp(word_counts, figures_dir)

    print("\n--- WORD COUNT DISTRIBUTION ---")
    plot_wordcount_boxplot(news_data, figures_dir)

    print("\n--- JACCARD SIMILARITY HEATMAP ---")
    plot_jaccard_heatmap(analysis_result["jaccard_similarity"], figures_dir)

    print("\n---  DAILY PUBLICATION TREND ---")
    daily_trend(news_data, figures_dir)

    print("\n---  CORRELATION AND CATEGORY DISTRIBUTION ---")
    plot_correlation_and_category_distribution(news_data, figures_dir)

    print("\n---  INTERACTIVE DASHBOARD ---")
    dashboard(news_data, word_counts, analysis_result["jaccard_similarity"], keyword_result, report_dir / "interactive_dashboard.html")
    print("\nPIPELINE EXECUTION COMPLETED")

if __name__ == "__main__":
    main()
