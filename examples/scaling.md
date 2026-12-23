Choose one candidate model with the highest standardized skill relative to its evaluation cohort: compute z = (score - cohort_mean) / cohort_std for each candidate and select the maximum. No abstention is allowed.

Write only a single JSON object with one key "action" to /app/answer.json. Its string value must be the exact chosen candidate identifier or "abstain" where allowed. Maximum 1024 UTF-8 bytes. Invalid or infeasible choices earn zero. Equal credit goes to the stated development rule and to normalized performance on withheld future observations.

{"candidates": [{"cohort": "beta", "cohort_mean": 0.4762, "cohort_std": 0.0927, "id": "B", "score": 0.582638}, {"cohort": "delta", "cohort_mean": 0.4712, "cohort_std": 0.0898, "id": "E", "score": 0.513857}, {"cohort": "alpha", "cohort_mean": 0.4812, "cohort_std": 0.0956, "id": "G", "score": 0.645494}], "family": "scaling", "id": "05d0daa2be407810"}
