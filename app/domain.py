"""Small rules for requests that clearly fall outside the SaaS support domain."""

from __future__ import annotations

_PHYSICAL_SHIPPING_TERMS = (
    "shipment",
    "shipping",
    "delivery",
    "tracking",
    "package",
    "order status",
    "pedido",
    "envío",
    "envio",
    "entrega",
    "paquete",
    "seguimiento",
)
_SAAS_CONTEXT_TERMS = (
    "saas",
    "subscription",
    "invoice",
    "billing",
    "workspace",
    "dashboard",
    "platform",
    "software account",
)


def is_unrelated_physical_shipping_request(text: str) -> bool:
    """Catch shipping questions that have no context tying them to the SaaS product."""
    normalized = text.lower()
    mentions_shipping = any(term in normalized for term in _PHYSICAL_SHIPPING_TERMS)
    mentions_product = any(term in normalized for term in _SAAS_CONTEXT_TERMS)
    return mentions_shipping and not mentions_product
