# Cross-session retrieval with different local embedding models

Compare the bundled 64-dimensional engine against local Model2Vec snapshots of minishlab/potion-base-8M (bf8b056651a2c21b8d2565580b8569da283cab23, 256 dimensions) and minishlab/potion-retrieval-32M (6fc8051fab2a1e0ee76689cf08c853792ac285e7, 512 dimensions). Use fresh in-memory databases and the same frozen wider_both scorer. No change to stored user embeddings or defaults.

The primary measure is complete evidence on the 277 LoCoMo multi-session comparison questions. Report development separately, plus all eligible, older, candidate coverage, displayed tokens and any evidence. Same eight slots and 256-token per-turn cap. Each model uses the budget of its own original first eight. This is a whole-pipeline comparison and those budgets can differ. Carry the best multi-session challenger into LongMemEval S, breaking ties on overall coverage. Do not infer answer quality or a universal best model from these reused datasets.
