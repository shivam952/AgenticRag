.PHONY: install index ask api test
install:
\tpython -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

index:
\tpython -m scripts.rag_cli index

ask:
\tpython -m scripts.rag_cli ask "$(Q)"

api:
\tuvicorn app.main:app --reload --port 8000

test:
\tpytest -q
