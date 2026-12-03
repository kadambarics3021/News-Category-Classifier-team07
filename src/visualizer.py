
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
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

def plot_jaccard_heatmap(jaccard_similarity, output_dir="reports/figures"):
    plt.figure(figsize=(18, 14))
    sns.heatmap(
        jaccard_similarity, annot=True, fmt=".2f", cmap="YlGnBu",
        vmin=0, vmax=1, linewidths=0.3, annot_kws={"size": 5},
        cbar_kws={"label": "Jaccard Similarity"}
    )
    plt.title("Jaccard Similarity Between News Categories")
    plt.xlabel("News Category")
    plt.ylabel("News Category")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path / "jaccard_heatmap.png", dpi=300)
    plt.show()
    plt.close()

def daily_trend(news_data, output_dir="reports/figures"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    daily_data = news_data.copy()
    daily_data["published_date"] = pd.to_datetime(daily_data["published_date"], errors="coerce")
    daily_data = daily_data.dropna(subset=["published_date"])
    daily_data["publication_day"] = daily_data["published_date"].dt.floor("D")
    daily_articles = daily_data.groupby("publication_day").size()
    daily_publishers = daily_data.groupby("publication_day")["source_key"].nunique()
    daily_stats = pd.concat([daily_articles, daily_publishers], axis=1).fillna(0)
    daily_stats.columns = ["articles", "publishers"]
    daily_stats = daily_stats.sort_index()

    rolling_average = daily_stats["articles"].rolling(window=7, min_periods=1).mean()
    rolling_std = daily_stats["articles"].rolling(window=7, min_periods=1).std().fillna(0)
    upper_bound = rolling_average + rolling_std
    lower_bound = (rolling_average - rolling_std).clip(lower=0)
    fig, ax1 = plt.subplots(figsize=(14, 7))

    ax1.plot(daily_stats.index, daily_stats["articles"], label="Daily Articles", linewidth=1.5)
    ax1.plot(daily_stats.index, rolling_average, label="7-Day Rolling Average", linestyle="--", linewidth=2)
    ax1.fill_between(daily_stats.index, lower_bound, upper_bound, alpha=0.2, label="Rolling Variation")
    ax1.set_xlabel("Publication Date")
    ax1.set_ylabel("Number of Articles")
    ax1.set_title("Daily Malayalam News Publication Trend")
    ax2 = ax1.twinx()
    ax2.plot(daily_stats.index, daily_stats["publishers"], color="tab:orange", alpha=0.7, label="Active Publishers")
    ax2.set_ylabel("Number of Active Publishers")
    peak_day = daily_stats["articles"].idxmax()
    peak_count = daily_stats.loc[peak_day, "articles"]
    ax1.annotate(f"Peak: {peak_count} articles", xy=(peak_day, peak_count), xytext=(10, 20), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path / "daily_trend.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_correlation_and_category_distribution(news_data, output_dir="reports/figures"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plot_data = news_data.copy()
    plot_data["title_word_count"] = plot_data["title"].fillna("").apply(lambda text: len(str(text).split()))
    plot_data["summary_word_count"] = plot_data["summary"].fillna("").apply(lambda text: len(str(text).split()))
    plot_data["body_word_count"] = plot_data["body"].fillna("").apply(lambda text: len(str(text).split()))
    numeric_data = plot_data[["title_word_count", "summary_word_count", "body_word_count", "word_count"]]
    correlation = numeric_data.corr(method="pearson")
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=axes[0])
    axes[0].set_title("Pearson Correlation Between Text Lengths")
    sns.violinplot(data=plot_data, x="category", y="word_count", ax=axes[1], inner="quartile", cut=0)
    axes[1].set_title("Article Word Count Distribution by Category")
    axes[1].set_xlabel("News Category")
    axes[1].set_ylabel("Article Word Count")
    axes[1].tick_params(axis="x", rotation=90)
    sns.despine()
    fig.tight_layout()
    fig.savefig(output_path / "category_analysis.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def dashboard(news_data, word_counts, jaccard_similarity, keyword_result, output_path="reports/interactive_dashboard.html"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_articles = len(news_data)
    total_categories = news_data["category"].nunique()
    total_publishers = news_data["source_key"].nunique()

    # Publication timeline with date-range slider
    dated_news = news_data.copy()
    dated_news["published_date"] = pd.to_datetime(
        dated_news["published_date"], errors="coerce"
    )
    dated_news = dated_news.dropna(subset=["published_date"])
    dated_news["Date"] = dated_news["published_date"].dt.floor("D")

    daily_stats = dated_news.groupby("Date").agg(
        Articles=("category", "size"),
        Publishers=("source_key", "nunique")
    ).reset_index()

    publication_fig = go.Figure()
    publication_fig.add_trace(go.Scatter(
        x=daily_stats["Date"],
        y=daily_stats["Articles"],
        name="Daily Articles",
        mode="lines",
        hovertemplate="Date: %{x|%d %b %Y}<br>Articles: %{y}<extra></extra>"
    ))
    publication_fig.add_trace(go.Scatter(
        x=daily_stats["Date"],
        y=daily_stats["Publishers"],
        name="Active Publishers",
        mode="lines",
        yaxis="y2",
        hovertemplate="Date: %{x|%d %b %Y}<br>Publishers: %{y}<extra></extra>"
    ))
    publication_fig.update_layout(
        title="Daily News Publication Trend",
        xaxis=dict(
            title="Publication Date",
            rangeslider=dict(visible=True),
            type="date"
        ),
        yaxis=dict(title="Number of Articles"),
        yaxis2=dict(
            title="Number of Publishers",
            overlaying="y",
            side="right"
        ),
        hovermode="x unified",
        height=550
    )

    # Category chart
    category_counts = news_data["category"].value_counts().reset_index()
    category_counts.columns = ["Category", "Articles"]
    category_fig = px.bar(
        category_counts.head(10),
        x="Category",
        y="Articles",
        title="Top 10 News Categories"
    )

    # Publisher chart
    publisher_counts = news_data["source_key"].value_counts().reset_index()
    publisher_counts.columns = ["Publisher", "Articles"]
    publisher_fig = px.bar(
        publisher_counts,
        x="Publisher",
        y="Articles",
        title="Articles by Publisher"
    )

    # Word count chart
    wordcount_fig = px.box(
        news_data,
        x="category",
        y="word_count",
        title="Article Length Across Categories"
    )
    wordcount_fig.update_layout(xaxis_tickangle=-90)

    # Zipf's Law chart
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

    # Jaccard similarity chart
    jaccard_fig = px.imshow(
        jaccard_similarity,
        labels=dict(
            x="News Category",
            y="News Category",
            color="Jaccard Similarity"
        ),
        x=jaccard_similarity.columns,
        y=jaccard_similarity.index,
        color_continuous_scale="YlGnBu",
        zmin=0,
        zmax=1,
        title="Jaccard Similarity Between News Categories"
    )
    jaccard_fig.update_layout(
        xaxis_tickangle=-90,
        height=850,
        width=1000
    )

    # TF-IDF keyword chart with category dropdown
    top_keywords = keyword_result["top_keywords"]
    keyword_fig = go.Figure()
    categories = top_keywords["Category"].unique()

    for i, category in enumerate(categories):
        category_data = top_keywords[
            top_keywords["Category"] == category
        ]
        keyword_fig.add_trace(go.Bar(
            x=category_data["TFIDF_Weight"],
            y=category_data["Token"],
            orientation="h",
            name=category,
            visible=(i == 0)
        ))

    buttons = []
    for i, category in enumerate(categories):
        visibility = [j == i for j in range(len(categories))]
        buttons.append(dict(
            label=category,
            method="update",
            args=[
                {"visible": visibility},
                {"title": f"Top 5 TF-IDF Keywords: {category}"}
            ]
        ))

    keyword_fig.update_layout(
        title=f"Top 5 TF-IDF Keywords: {categories[0]}",
        xaxis_title="TF-IDF Weight",
        yaxis_title="Keyword",
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            showactive=True,
            x=1.02,
            y=1
        )],
        height=500
    )

    # Save standalone offline dashboard
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("<html><head><title>Kerala Malayalam News Dashboard</title></head><body>")
        file.write("<h1>Kerala Malayalam News – Interactive Dashboard</h1>")
        file.write(f"<h2>Total Articles: {total_articles}</h2>")
        file.write(f"<h2>Categories: {total_categories}</h2>")
        file.write(f"<h2>Publishers: {total_publishers}</h2>")

        figures = [
            publication_fig,
            category_fig,
            publisher_fig,
            wordcount_fig,
            zipf_fig,
            jaccard_fig,
            keyword_fig
        ]

        for i, figure in enumerate(figures):
            file.write(figure.to_html(
                full_html=False,
                include_plotlyjs=(i == 0)
            ))

        file.write("</body></html>")

    print(f"Dashboard saved successfully at: {output_path}")
