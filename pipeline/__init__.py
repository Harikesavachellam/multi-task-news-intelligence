"""Research and training pipeline for the Multi-Task News Intelligence System.

This package holds everything that happens *before* the Streamlit app runs:
data preparation, exploratory analysis, model training and evaluation.

The serving code lives separately in ``news-intelligence-app/`` and never
imports from here -- the app only reads the artifacts this pipeline writes.
That one-way dependency is deliberate: the app must be deployable to EC2
without carrying gensim, spaCy's full pipeline or the training datasets.
"""

__version__ = "1.0.0"
