# Retrieval comparison

Baseline tickets: 60 (synthetic)  
Challenging tickets: 30 (synthetic paraphrases)  
Top-k: 4  
Embedding deployment: `text-embedding-3-small`

| Dataset | Retrieval method | Hit@1 | Hit@4 | MRR |
|---|---|---:|---:|---:|
| Original labeled set (60) | BM25 + TF-IDF | 0.783 | 0.950 | 0.857 |
| Original labeled set (60) | Azure embedding cosine | 0.833 | 0.950 | 0.882 |
| Original labeled set (60) | Reciprocal Rank Fusion (RRF) | 0.850 | 0.950 | 0.892 |
| Challenging paraphrases (30) | BM25 + TF-IDF | 0.833 | 1.000 | 0.906 |
| Challenging paraphrases (30) | Azure embedding cosine | 1.000 | 1.000 | 1.000 |
| Challenging paraphrases (30) | Reciprocal Rank Fusion (RRF) | 1.000 | 1.000 | 1.000 |
| Combined (90) | BM25 + TF-IDF | 0.800 | 0.967 | 0.873 |
| Combined (90) | Azure embedding cosine | 0.889 | 0.967 | 0.921 |
| Combined (90) | Reciprocal Rank Fusion (RRF) | 0.900 | 0.967 | 0.928 |

Azure embedding tokens: 3370  
Estimated embedding cost: $0.00000000 total ($0.00000000/ticket)

## Challenging-set top-1 ranking disagreements

| Ticket | Expected article | BM25 + TF-IDF top-1 | Azure vector top-1 | RRF top-1 |
|---|---|---|---|---|
| T-063 | KB-002 | KB-015 | KB-002 | KB-002 |
| T-064 | KB-002 | KB-015 | KB-002 | KB-002 |
| T-071 | KB-006 | KB-005 | KB-006 | KB-006 |
| T-081 | KB-011 | KB-007 | KB-011 | KB-011 |
| T-082 | KB-011 | KB-008 | KB-011 | KB-011 |

Hit@k counts a ticket as found when at least one expected article appears in the top-k. MRR uses
the rank of the first expected article. The challenge set uses paraphrases written from the same
help-centre articles and is a stress test, not an independent measure of production performance.
This estimate uses the configured $0.00 per-million-token rate and is not Azure billing data; set `COST_PER_MILLION_EMBEDDING_TOKENS_USD` for a provider-rate estimate.
