"""The service layer: one place that turns a question into verified evidence.

The API (Phase 8) and the MCP server (Phase 9) are both thin edges over this package, so they
cannot drift apart: same retriever, same verifier, same answer shape.
"""
