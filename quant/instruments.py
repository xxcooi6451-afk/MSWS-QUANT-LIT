"""P2 Task4 成本模型库：品种表。"""


def instrument_type(code: str) -> str:
    """'etf' | 'stock'。沪市 5/11 开头（sh5、sh11）与深市 15 开头（sz15）为 ETF，其余股票。"""
    if not code:
        return "stock"
    prefix = code.lower()
    if prefix.startswith("sh"):
        rest = prefix[2:]
        return "etf" if rest.startswith(("5", "11")) else "stock"
    if prefix.startswith("sz"):
        rest = prefix[2:]
        return "etf" if rest.startswith("15") else "stock"
    return "stock"
