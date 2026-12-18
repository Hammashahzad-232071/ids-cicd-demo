# ids-cicd-demo
CICIDS-2017 intrusion detection: Angular UI + PHP 8 REST Gateway + Python/Flask Random Forest (Auto-IG Elbow & Tree-Path XAI), Decoupled & E2E GitHub Actions CI/CD, and Docker Compose.

- **Local dev (Python + Angular):** `.\.venv\Scripts\python.exe backend\app.py` then `cd frontend && npx ng serve`
- **Full 3-tier Docker Compose (Angular/Nginx → PHP 8 API → Flask ML):** `docker compose up --build` (UI at `http://localhost:4200`, PHP API at `http://localhost:8000`, ML engine at `http://localhost:5000`)
