"""Allow ``python -m rag_regress`` as an alternative to the ``rag-regress`` script."""

from rag_regress.cli import app

app(prog_name="rag-regress")
