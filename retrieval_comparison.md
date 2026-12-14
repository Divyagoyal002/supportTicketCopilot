# Retrieval comparison

Baseline tickets: 60 (synthetic)  
Challenging tickets: 30 (synthetic paraphrases)  
Top-k: 4  
Embedding deployment: `text-embedding-3-small`

| Dataset | Retrieval method | Hit@1 | Hit@4 | MRR |
|---|---|---:|---:|---:|
| Original labeled set (60) | BM25 + TF-IDF | 0.850 | 0.950 | 0.893 |
| Original labeled set (60) | Azure embedding cosine | 0.867 | 0.983 | 0.912 |
| Original labeled set (60) | Reciprocal Rank Fusion (RRF) | 0.883 | 0.950 | 0.912 |
| Challenging paraphrases (30) | BM25 + TF-IDF | 0.933 | 1.000 | 0.961 |
| Challenging paraphrases (30) | Azure embedding cosine | 0.967 | 1.000 | 0.983 |
| Challenging paraphrases (30) | Reciprocal Rank Fusion (RRF) | 1.000 | 1.000 | 1.000 |
| Combined (90) | BM25 + TF-IDF | 0.878 | 0.967 | 0.916 |
| Combined (90) | Azure embedding cosine | 0.900 | 0.989 | 0.936 |
| Combined (90) | Reciprocal Rank Fusion (RRF) | 0.922 | 0.967 | 0.942 |

Azure embedding tokens: 3601  
Estimated embedding cost: $0.00007202 total ($0.00000080/ticket)

## Challenging-set top-1 ranking disagreements

| Ticket | Expected article | BM25 + TF-IDF top-1 | Azure vector top-1 | RRF top-1 |
|---|---|---|---|---|
| T-062 | KB-001 | KB-001 | KB-003 | KB-001 |
| T-065 | KB-003 | KB-004 | KB-003 | KB-003 |
| T-071 | KB-006 | KB-008 | KB-006 | KB-006 |

Hit@k counts a ticket as found when at least one expected article appears in the top-k. MRR uses
the rank of the first expected article. The challenge set uses paraphrases written from the same
help-centre articles and is a stress test, not an independent measure of production performance.
This estimate uses the Azure Global Standard reference rate for text-embedding-3-small ($0.02/M input tokens); actual prices vary by deployment.
