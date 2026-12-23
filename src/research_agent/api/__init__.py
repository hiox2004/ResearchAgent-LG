"""The HTTP edge: a FastAPI app that exposes ResearchService over JSON.

What: `create_app()` builds the FastAPI application with the endpoints /health, /papers and
/search, plus the request-id middleware and the consistent error shape.

Why: a web client, curl or another service should reach the same evidence system the evals
measured, without knowing anything about retrievers. The app holds no business logic. It
validates input, calls ResearchService, and turns the result into JSON.

How it fits: service/factory.py builds the real service; tests inject a fake one through
`create_app(service_factory=...)`. scripts/serve_api.py runs the app with uvicorn.
"""

from research_agent.api.app import ApiError, create_app

__all__ = ["ApiError", "create_app"]
