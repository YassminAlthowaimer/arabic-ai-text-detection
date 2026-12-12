# Detection of AI-Generated Arabic Text

## Abstract
The study used 36,478 unique Arabic abstracts. The validation-selected model was BERT + neural network, with held-out accuracy 0.9689, F1 0.9829 and ROC-AUC 0.9894.

## Introduction
The objective is binary classification of Arabic research abstracts as human-written or AI-generated.

## Related work
Stylometry measures writing patterns, TF-IDF captures lexical information, and BERT-derived embeddings capture contextual information. The dataset authors investigate Arabic AI-text detection across several generation approaches and models.

## Dataset description
Source: KFUPM-JRCAI/arabic-generated-abstracts. Human=0; AI=1. The grouped split contains 25,529 training, 5,458 validation and 5,491 test texts. Exact normalized duplicates and conflicting labels were removed.

## Methodology
Arabic normalization, stop-word removal and ISRI stemming support TF-IDF. Features 22, 44, 66 and 88 describe entropy, proper nouns, genitives and sentence similarity. Logistic regression, SVM, random forest and a BERT-derived neural network are evaluated.

## Results and analysis
Style-only F1=0.8126; TF-IDF-only F1=0.9688; combined F1=0.9702. The difference between combined and TF-IDF alone is +0.0014. The best combined traditional model is Linear SVM. The largest assigned-feature permutation effect is f22_entropy (+0.0047 F1). False positives: 43; false negatives: 128. The highest observed source-level error rate is for human; source sample sizes are reported separately.

## Conclusion and future work
Results are limited to research abstracts and the included generation models. Automatic POS and case tags may be incorrect; long sentences may be truncated by the encoder. Future work can validate grammatical tags manually and evaluate unseen models and domains.
