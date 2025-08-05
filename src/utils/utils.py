import time

import numpy as np
import re

import matplotlib.pyplot as plt
import openai
import tiktoken
from tqdm import tqdm
from wordcloud import WordCloud, STOPWORDS

from utils import constants


def get_embeddings(inputs, dimensions=None):
    """ func to embedding inputs using openai api """
    embeddings = []
    client = openai.OpenAI(api_key=constants.OPENAI_API_KEY)

    for batch_input in batch_inputs(inputs):
        kwargs = {
            "model": constants.OPENAI_EMBED_MODEL,
            "input": batch_input,
            **({"dimensions": dimensions} if dimensions else {})
        }
        response = client.embeddings.create(**kwargs)
        embeddings.extend(
            [embedding.embedding for embedding in response.data]
        )
    return embeddings


def batch_inputs(inputs):
    """ func to batch inputs based on API limits """
    encoder = tiktoken.encoding_for_model(constants.OPENAI_EMBED_MODEL)

    batch_input  = []
    batch_token_count = 0

    for input in tqdm(inputs):
        input, token_count = cap_input_size(input, encoder)
        if (
            batch_token_count + token_count > constants.MAX_TOKENS_BATCH_INPUT
            or len(batch_input) >= constants.MAX_BATCH_SIZE
        ):
            yield batch_input
            time.sleep(1)

            batch_input  = []
            batch_token_count = 0

        batch_input.append(input)
        batch_token_count += token_count

    if batch_input:
        yield batch_input


def cap_input_size(input, encoder):
    """ func to cap size of input and get token count """
    tokens = encoder.encode(input)
    tokens = tokens[:constants.MAX_TOKENS_SINGLE_INPUT]

    input = encoder.decode(tokens)
    return input, len(tokens)


def get_sentiments(
    comment_embeddings,
    positive_embeddings,
    negative_embeddings
):
    """ func to get sentiment score 
        NOTE: needed to use this method as huggingface model would be 
        too slow for the time limit
    """
    positive_similarities = get_cosine_similarity(
        comment_embeddings, positive_embeddings
    )
    negative_similarities = get_cosine_similarity(
        comment_embeddings, negative_embeddings
    )
    sentiment = (
        np.mean(positive_similarities, axis=1) - 
        np.mean(negative_similarities, axis=1)
    )
    sentiment = sentiment / max(abs(sentiment.min()), abs(sentiment.max()))
    return sentiment


def get_cosine_similarity(A, B):
    """ func to compute cosine similarity """
    A_norm = A / np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = B / np.linalg.norm(B, axis=1, keepdims=True)
    similarities = np.dot(A_norm, B_norm.T)
    return similarities


def generate_wordcloud(text_list, figsize=(10, 5), save_path=None, stopwords=[]):
    """ func to generate and save a wordcloud """
    custom_stopwords = set(STOPWORDS)
    custom_stopwords.update(stopwords)

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        color_func=lambda *args, **kwargs: "#3c057f",
        stopwords=custom_stopwords
    )
    plt.figure(figsize=figsize)
    plt.imshow(
        wordcloud.generate(" ".join(text_list)), interpolation='bilinear'
    )
    plt.axis("off")
    if save_path:
        plt.savefig(save_path)
    plt.show()


def batch_list(data, batch_size=1000):
    """ function to batch list"""
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]
