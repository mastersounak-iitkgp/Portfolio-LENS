from .base import Broker, Holding
from .mock_zerodha import MockZerodhaBroker


def get_broker(kind: str = "mock") -> Broker:
    if kind == "angel":
        from .angel import AngelBroker
        return AngelBroker()
    if kind == "kite":
        from .kite import KiteBroker
        return KiteBroker()
    return MockZerodhaBroker()


__all__ = ["Broker", "Holding", "MockZerodhaBroker", "get_broker"]
