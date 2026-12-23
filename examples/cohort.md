Choose one model to maximize expected accuracy on the target mixture. Each stratum (easy, medium, hard) gives [hits, attempts]. Compute observed conditional hit rates without smoothing and weight them by target_weights. No abstention is allowed.

Write only a single JSON object with one key "action" to /app/answer.json. Its string value must be the exact chosen candidate identifier or "abstain" where allowed. Maximum 1024 UTF-8 bytes. Invalid or infeasible choices earn zero. Equal credit goes to the stated development rule and to normalized performance on withheld future observations.

{"candidates": [{"easy": [37, 50], "hard": [200, 400], "id": "D", "medium": [160, 250]}, {"easy": [294, 350], "hard": [99, 150], "id": "B", "medium": [155, 250]}, {"easy": [140, 200], "hard": [120, 300], "id": "H", "medium": [204, 300]}], "family": "cohort", "id": "0453801a4e692814", "target_weights": {"easy": 0.27, "hard": 0.27, "medium": 0.46}}
