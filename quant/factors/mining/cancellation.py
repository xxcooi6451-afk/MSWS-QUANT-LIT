"""Control-flow exceptions shared by mining services and search engines."""


class MiningCancelled(Exception):
    """Stop a search at a cooperative cancellation checkpoint."""

