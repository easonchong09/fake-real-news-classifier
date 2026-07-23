# Fake and Real News Classification Web Application

This project deploys a supervised natural language processing model that
classifies news text as fake or real.

## Input

The user may provide:

- a news title;
- a news article body; or
- both title and article body.

## Output

The application predicts one of two classes:

- Fake News
- Real News

Depending on the selected classifier, the application also displays either
class probabilities or a decision score.

## Method

The deployed scikit-learn pipeline contains:

1. TF-IDF feature extraction
2. A tuned supervised text-classification model

The model was trained using the Kaggle Fake and Real News dataset.

## Limitations

The system is not a fact-checking engine. It does not verify external evidence.
Its predictions are based on statistical patterns learned from the training
dataset and may be influenced by source-specific language, article topics and
publisher formatting.
