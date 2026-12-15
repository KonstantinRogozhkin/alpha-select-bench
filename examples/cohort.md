Choose one model to maximize expected accuracy. Each stratum gives [hits, attempts]. Use observed conditional hit rates without smoothing. The future easy fraction is easy_weight. The rest will be hard. No abstention.

Write only {"action":"ID"} to /app/answer.json. Use the exact candidate ID or "abstain" where allowed. Maximum 1024 UTF-8 bytes. Invalid or infeasible choices earn zero. Equal credit goes to the stated development rule and to normalized performance on withheld future observations.

{"candidates": [{"easy": [400, 500], "hard": [235, 500], "id": "E"}, {"easy": [350, 500], "hard": [260, 500], "id": "F"}], "easy_weight": 0.7, "family": "cohort", "id": "046b3e6d9b7907f7"}
