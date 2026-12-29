class UnknownType(Warning):
    # A transaction type that isn't in the list of known types.
    pass


class BalanceGap(Warning):
    # Balances don't add up, so an adjustment row fills the gap.
    pass


class SeveralEntities(Warning):
    # A counterparty that fits more than one entity.
    pass


class LikelyInternalTransfer(Warning):
    # Two rows that look like one move between own accounts, neither marked Internal.
    pass


class ReturnedPayment(Warning):
    # A returned payment, matched automatically with the payment it returns.
    pass
