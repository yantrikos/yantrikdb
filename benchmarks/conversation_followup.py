"""One scoped follow-up vs another global recall, using identical top_k.

python benchmarks/conversation_followup.py INPUT.json OUTPUT.jsonl [--refine]
All arms retain the initial eight positions. Add at most four, each with
a 256-token maximum. No label is passed into session selection.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from conversation_rank import rank


if __name__ == "__main__":
    refine = sys.argv[3:] == ["--refine"]
    task = partial(rank, followup=not refine, refine=refine)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    with (
        Path(sys.argv[2]).open("x", encoding="utf8") as out,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        for i, row in enumerate(pool.map(task, data), 1):
            print(json.dumps(row), file=out, flush=True)
            if i % 50 == 0:
                print(i, flush=True)
