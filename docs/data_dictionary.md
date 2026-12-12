# Data dictionary

- raw_text: original abstract
- clean_text: normalized, stop-word filtered and stemmed abstract
- label: 0 human, 1 AI
- source_model: source of text
- generation_method: dataset split
- source_row: source record identifier
- group_id: normalized original abstract group
- text_key: normalized deduplication key
- split: train, validation or test
- f22_entropy: word-frequency entropy in bits
- f44_proper_nouns: predicted proper noun tokens
- f66_genitives: predicted genitive nominal tokens
- f88_semantic_similarity: mean sentence-pair cosine similarity
