import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

def plotkp(word_counts, output_dir="reports/figures"):
    top_1000 = word_counts.most_common(1000)
    ranks = range(1, len(top_1000) + 1)
    frequencies = [frequency for word, frequency in top_1000]

    plt.figure(figsize=(10, 6))
    plt.plot(ranks, frequencies)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Word Rank (log scale)")
    plt.ylabel("Word Frequency (log scale)")
    plt.title("Zipf's Law in Malayalam News Articles")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path / "graphplot.png", dpi=300)
    plt.show()
    plt.close()

def plot_wordcount_boxplot(news_data, output_dir="reports/figures"):
    plt.figure(figsize=(14, 7))

    sns.boxplot(data=news_data, x="category", y="word_count")

    plt.xticks(rotation=90)
    plt.xlabel("News Category")
    plt.ylabel("Article Word Count")
    plt.title("Article Word Count Distribution Across Categories")
    plt.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path / "wordcount_boxplot.png", dpi=300)
    plt.show()
    plt.close() 

def dashboard(news_data, word_counts, output_path="reports/interactive_dashboard.html"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_articles = len(news_data)
    total_categories = news_data["category"].nunique()
    total_publishers = news_data["source_key"].nunique()
    category_counts = news_data["category"].value_counts().reset_index()
    category_counts.columns = ["Category", "Articles"]

    category_fig = px.bar(category_counts.head(10), x="Category", y="Articles",title="Top 10 News Categories")
    publisher_counts = news_data["source_key"].value_counts().reset_index()
    publisher_counts.columns = ["Publisher", "Articles"]
    publisher_fig = px.bar(publisher_counts, x="Publisher", y="Articles", title="Articles by Publisher")

    wordcount_fig = px.box(
        news_data,
        x="category",
        y="word_count",
        title="Article Length Across Categories"
    )

    wordcount_fig.update_layout(xaxis_tickangle=-90)
    top_1000 = word_counts.most_common(1000)
    ranks = list(range(1, len(top_1000) + 1))
    frequencies = [frequency for word, frequency in top_1000]

    zipf_fig = go.Figure()
    zipf_fig.add_trace(go.Scatter(
        x=ranks,
        y=frequencies,
        mode="lines",
        name="Word Frequency"
    ))

    zipf_fig.update_layout(
        title="Zipf's Law - Malayalam Word Frequency",
        xaxis_title="Word Rank (log scale)",
        yaxis_title="Word Frequency (log scale)",
        xaxis_type="log",
        yaxis_type="log"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("<html><head><title>Kerala Malayalam News Dashboard</title></head><body>")
        file.write("<h1>Kerala Malayalam News – Interactive Dashboard</h1>")
        file.write(f"<h2>Total Articles: {total_articles}</h2>")
        file.write(f"<h2>Categories: {total_categories}</h2>")
        file.write(f"<h2>Publishers: {total_publishers}</h2>")

        file.write(category_fig.to_html(full_html=False, include_plotlyjs="cdn"))
        file.write(publisher_fig.to_html(full_html=False, include_plotlyjs=False))
        file.write(wordcount_fig.to_html(full_html=False, include_plotlyjs=False))
        file.write(zipf_fig.to_html(full_html=False, include_plotlyjs=False))

        file.write("</body></html>")

    print(f"Dashboard saved successfully at: {output_path}")