"""Drop-in Kaggle Benchmarks notebook script for AlphaSelectBench v0.2.

Requires ``kaggle-benchmarks`` inside a Kaggle Benchmarks environment (or any
local environment with ``kaggle_benchmarks`` installed).
"""

import kaggle_benchmarks as kbench

from alphaselect.kaggle_bench import register_kaggle_tasks

# Register both the explicit-rule track and the unprompted diagnostic track.
explicit = register_kaggle_tasks(kbench, seed="public", track="explicit")
diagnostic = register_kaggle_tasks(kbench, seed="public", track="diagnostic")

# Run the full 120-task paired suite on the default Kaggle LLM actor.
explicit_score = explicit["suite_task"].run(kbench.llm)
diagnostic_score = diagnostic["suite_task"].run(kbench.llm)
print(f"AlphaSelectBench v0.2 explicit={explicit_score:.4f} diagnostic={diagnostic_score:.4f}")
