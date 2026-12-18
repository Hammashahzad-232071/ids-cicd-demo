from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def test_required_files():
    for p in [
        "backend/app.py",
        "backend/explainer.py",
        "backend/feature_selection.py",
        "backend/models/model_bundle.joblib",
        "backend/test_payload.json",
        "backend/Dockerfile",
        "php-api/index.php",
        "php-api/lib.php",
        "php-api/Dockerfile",
        "php-api/.dockerignore",
        "php-api/tests/ApiTest.php",
        "data/sample_inputs.csv",
        ".github/workflows/pages.yml",
        ".github/workflows/backend-ci.yml",
        ".github/workflows/frontend-ci.yml",
        ".github/workflows/integration-e2e.yml",
        ".gitignore",
        ".env.example",
        ".dockerignore",
        "compose.yaml",
        "frontend/proxy.conf.json",
        "frontend/package.json",
        "frontend/Dockerfile",
        "frontend/nginx.conf",
    ]:
        assert (ROOT / p).exists(), f"missing {p}"

def test_gitignore_entries():
    txt = (ROOT / ".gitignore").read_text()
    for e in [".venv/", ".env", "frontend/node_modules/", "frontend/dist/", "__pycache__/", ".angular/"]:
        assert e in txt
