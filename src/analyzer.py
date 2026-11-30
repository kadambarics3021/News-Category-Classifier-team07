import pandas as pd
import numpy as np
import re
import unicodedata

def calculate_tfidf_numpy(df, text_column='body', max_features=500):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if df.empty:
        raise ValueError("DataFrame cannot be empty")

    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' not found")

    if not isinstance(max_features, int) or isinstance(max_features, bool) or max_features <= 0:
        raise ValueError("max_features must be a positive integer")

    documents = df[text_column].fillna("").astype(str)
    word_counts = []
    document_frequency = {}
    total_frequency = {}

    for text in documents:

        text = unicodedata.normalize('NFC', text.lower())

        text = (
        text.replace('\u200b', '')
            .replace('\ufeff', '')
            .replace('\u200e', '')
            .replace('\u2060', '')
            .replace('\u00ad', '')
    )

        words = re.findall(
            r'[\u0D00-\u0D7F\u200C\u200D]+|[a-zA-Z0-9]+',
            text
        )

        counts = {}

        for word in words:
            counts[word] = counts.get(word, 0) + 1
            total_frequency[word] = total_frequency.get(word, 0) + 1

        word_counts.append(counts)

        for word in counts:
            document_frequency[word] = document_frequency.get(word, 0) + 1

    # Select the most frequent vocabulary terms
    vocabulary = sorted(
        total_frequency,
        key=lambda word: total_frequency[word],
        reverse=True
    )[:max_features]

    if len(vocabulary) == 0:
        raise ValueError("No valid words found in the documents")

    word_index = {}

    for i, word in enumerate(vocabulary):
        word_index[word] = i

    # Create TF matrix
    tf_matrix = np.zeros(
        (len(documents), len(vocabulary)),
        dtype=np.float32
    )

    for i, counts in enumerate(word_counts):

        total_words = sum(counts.values())

        if total_words > 0:

            for word, count in counts.items():

                if word in word_index:
                    j = word_index[word]
                    tf_matrix[i, j] = count / total_words

    # Calculate IDF
    idf_array = np.zeros(len(vocabulary), dtype=np.float32)

    for i, word in enumerate(vocabulary):
        df_value = document_frequency[word]
        idf_array[i] = np.log(len(documents) / df_value)

    # Verify TF-IDF calculation
    tf_matrix *= idf_array

    sample_size = min(5, len(documents))

    expected_tfidf = np.zeros((sample_size, len(vocabulary)))

    for i in range(sample_size):
        for j, word in enumerate(vocabulary):
            total_words = sum(word_counts[i].values())

            if total_words > 0:
                tf = word_counts[i].get(word, 0) / total_words
                idf = np.log(len(documents) / document_frequency[word])
                expected_tfidf[i, j] = tf * idf

    verified = np.allclose(
        tf_matrix[:sample_size],
        expected_tfidf
    )

    return tf_matrix, idf_array, vocabulary, verified

def calculate_idf_numpy(df, text_column='body', max_features=500):

        documents = df[text_column].fillna("").astype(str)

        document_frequency = {}
        total_frequency = {}

        for text in documents:

            text = unicodedata.normalize('NFC', text.lower())

            text = (
                text.replace('\u200b', '')
                    .replace('\ufeff', '')
                    .replace('\u200e', '')
                    .replace('\u2060', '')
                    .replace('\u00ad', '')
            )

            words = re.findall(
                r'[\u0D00-\u0D7F\u200C\u200D]+|[a-zA-Z0-9]+',
                text
            )

            counts = {}

            for word in words:
                counts[word] = counts.get(word, 0) + 1
                total_frequency[word] = total_frequency.get(word, 0) + 1

            for word in counts:
                document_frequency[word] = document_frequency.get(word, 0) + 1

        vocabulary = sorted(
            total_frequency,
            key=lambda word: total_frequency[word],
            reverse=True
        )[:max_features]

        idf_array = np.zeros(len(vocabulary), dtype=np.float32)

        for i, word in enumerate(vocabulary):
            idf_array[i] = np.log(
                len(documents) / document_frequency[word]
            )

        expected_idf = np.zeros(len(vocabulary))

        for i, word in enumerate(vocabulary):
            expected_idf[i] = np.log(
                len(documents) / document_frequency[word]
            )

        verified = np.allclose(idf_array, expected_idf)

        return idf_array, vocabulary, verified
        



def analyze_high_idf_tokens(df, text_column='body', category_column='category'):

    idf, vocabulary, verified = calculate_idf_numpy(df)

    average_idf = np.mean(idf)
    std_idf = np.std(idf)

    threshold = average_idf + std_idf

    high_idf_mask = idf > threshold

    high_idf_words = np.array(vocabulary)[high_idf_mask]

    high_idf_set = set(high_idf_words)

    categories = df[category_column].dropna().unique()

    category_vocabularies = {}

    for category in categories:

        category_data = df[df[category_column] == category]

        words_set = set()

        for text in category_data[text_column].fillna('').astype(str):

            text = unicodedata.normalize('NFC', text.lower())

            text = (
                text.replace('\u200b', '')
                    .replace('\ufeff', '')
                    .replace('\u200e', '')
                    .replace('\u2060', '')
                    .replace('\u00ad', '')
            )

            words = re.findall(
                r'[\u0D00-\u0D7F\u200C\u200D]+|[a-zA-Z0-9]+',
                text
            )

            for word in words:

                if word in high_idf_set:
                    words_set.add(word)

        category_vocabularies[category] = words_set

    similarity = np.zeros((len(categories), len(categories)))

    for i in range(len(categories)):
        for j in range(len(categories)):

            words_a = category_vocabularies[categories[i]]
            words_b = category_vocabularies[categories[j]]

            intersection = words_a & words_b
            union = words_a | words_b

            if len(union) > 0:
                similarity[i, j] = len(intersection) / len(union)

    similarity_df = pd.DataFrame(
        similarity,
        index=categories,
        columns=categories
    )

    return {
        'average_idf': average_idf,
        'std_idf': std_idf,
        'threshold': threshold,
        'high_idf_words': high_idf_words,
        'category_vocabularies': category_vocabularies,
        'jaccard_similarity': similarity_df,
        'verified': verified
    }


def analyze_article_regression(df, body_column='body', headline_column='title', category_column='category'):

    body_length = df[body_column].fillna('').astype(str).str.split().str.len()
    headline_length = df[headline_column].fillna('').astype(str).str.split().str.len()

    X = body_length.values
    Y = headline_length.values

    X_matrix = np.column_stack((np.ones(len(X)), X))

    coefficients = np.linalg.lstsq(X_matrix, Y, rcond=None)[0]

    intercept = coefficients[0]
    slope = coefficients[1]

    predicted = X_matrix @ coefficients

    ss_total = np.sum((Y - np.mean(Y)) ** 2)
    ss_residual = np.sum((Y - predicted) ** 2)

    if ss_total > 0:
        r2 = 1 - (ss_residual / ss_total)
    else:
        r2 = 0

    category_slopes = {}
    category_r2 = {}

    for category in df[category_column].dropna().unique():

        category_data = df[df[category_column] == category]

        X = category_data[body_column].fillna('').astype(str).str.split().str.len().values
        Y = category_data[headline_column].fillna('').astype(str).str.split().str.len().values

        X_matrix = np.column_stack((np.ones(len(X)), X))

        coefficients = np.linalg.lstsq(X_matrix, Y, rcond=None)[0]

        predicted = X_matrix @ coefficients

        category_slopes[category] = coefficients[1]

        ss_total = np.sum((Y - np.mean(Y)) ** 2)
        ss_residual = np.sum((Y - predicted) ** 2)

        if ss_total > 0:
            category_r2[category] = 1 - (ss_residual / ss_total)
        else:
            category_r2[category] = 0

    return {
        'intercept': intercept,
        'slope': slope,
        'r2': r2,
        'category_slopes': category_slopes,
        'category_r2': category_r2
    }



def analyze_publisher_volume(df, publisher_column='source_key', category_column='category'):

    publisher_counts = df[publisher_column].value_counts()

    publisher_percentage = df[publisher_column].value_counts(normalize=True) * 100

    category_counts = df[category_column].value_counts()

    category_percentage = df[category_column].value_counts(normalize=True) * 100

    publisher_category = df.groupby(
        [publisher_column, category_column]
    ).size().unstack(fill_value=0)

    columns = ['published_date', 'title', 'summary', 'body', category_column]

    non_missing_counts = df.groupby(publisher_column)[columns].count()

    missingness = 100 - (
        non_missing_counts.div(publisher_counts, axis=0) * 100
    )

    return {
        'publisher_counts': publisher_counts,
        'publisher_percentage': publisher_percentage,
        'category_counts': category_counts,
        'category_percentage': category_percentage,
        'publisher_category': publisher_category,
        'non_missing_counts': non_missing_counts,
        'missingness': missingness
    }


def analyze_publisher_category(df, publisher_column='source_key', category_column='category', body_column='body', top_n=8):

    top_categories = df[category_column].value_counts().head(top_n).index

    top_data = df[df[category_column].isin(top_categories)]

    cross_tab = pd.crosstab(
        top_data[publisher_column],
        top_data[category_column]
    )

    word_count = df[body_column].fillna('').astype(str).str.split().str.len()

    top_data = top_data.copy()

    top_data['article_word_count'] = word_count.loc[top_data.index]

    pivot = top_data.pivot_table(
        values='article_word_count',
        index=publisher_column,
        columns=category_column,
        aggfunc='mean',
        margins=True
    )

    return {
        'top_categories': top_categories,
        'cross_tab': cross_tab,
        'pivot_table': pivot
    }



def rank_category_keywords(result, top_n=5):

    centroids = result['centroids']
    vocabulary = result['vocabulary']

    wide_df = pd.DataFrame.from_dict(
        centroids,
        orient='index',
        columns=vocabulary
    )

    wide_df.index.name = 'Category'

    wide_df = wide_df.reset_index()

    df_long = pd.melt(
        wide_df,
        id_vars=['Category'],
        var_name='Token',
        value_name='TFIDF_Weight'
    )

    top_keywords = df_long.groupby(
        'Category'
    ).apply(
        lambda x: x.nlargest(top_n, 'TFIDF_Weight'),
        include_groups=False
    ).reset_index(level=0)

    top_keywords = top_keywords.reset_index(drop=True)

    return {
        'long_format': df_long,
        'top_keywords': top_keywords
    }
