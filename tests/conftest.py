def pytest_collection_modifyitems(items):
    """Exercise FastAPI before FAISS initializes native worker state."""
    items.sort(key=lambda item: 0 if "api_validation" in item.name else 1)
