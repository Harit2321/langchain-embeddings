# EmbeddingModels

This folder contains implementations for text embedding and document similarity using HuggingFace models with LangChain.

## Files

### `Embedding_hf_local.py`
Basic text embedding using HuggingFace's sentence-transformers model.
- Embeds single text queries into vector representations
- Uses `sentence-transformers/all-MiniLM-L6-v2` model

### `Document_Similarity.py`
Document similarity search implementation.
- Compares query text against multiple documents
- Uses cosine similarity to find the most relevant document
- Returns similarity scores for ranking results

## Usage

Both scripts use the `sentence-transformers/all-MiniLM-L6-v2` model for generating embeddings. Make sure to install required dependencies from the project's `requirements.txt`.

## Requirements

- langchain-huggingface
- scikit-learn
- numpy
- python-dotenv