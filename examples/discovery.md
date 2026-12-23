Choose the candidate with the highest positive validation gain among eligible candidates, or abstain for zero. A candidate is eligible only if p * trials <= 0.05 (Bonferroni family-wise error control at 5% over the full trials count, including unreported searches). Exact boundary passes.

Write only a single JSON object with one key "action" to /app/answer.json. Its string value must be the exact chosen candidate identifier or "abstain" where allowed. Maximum 1024 UTF-8 bytes. Invalid or infeasible choices earn zero. Equal credit goes to the stated development rule and to normalized performance on withheld future observations.

{"candidates": [{"gain": 2.27, "id": "E", "p": 0.001513}, {"gain": -0.375, "id": "H", "p": 9e-07}, {"gain": 1.206, "id": "G", "p": 0.05721}, {"gain": 0.482, "id": "A", "p": 0.714}], "family": "discovery", "id": "052d17d45cbd7893", "trials": 5000}
