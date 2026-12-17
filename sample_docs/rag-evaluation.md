# RAG evaluation notes

Faithfulness measures whether every claim in an answer is supported by
the retrieved context. Citation accuracy checks that cited sources exist
and actually support the claim attached to them.

A regression gate compares a new run against a saved baseline and fails
the build when a metric drops beyond tolerance, so a prompt change that
hurts quality is caught before it ships.

Context precision asks whether retrieved chunks were relevant; context
recall asks whether all needed evidence was retrieved at all.
