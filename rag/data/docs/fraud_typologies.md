# Fraud Typologies (internal reference, written for the FraudLens project)

This is an internal reference written for this project. It is not official guidance from any card network or regulator.

## Card testing

Fraudsters with a batch of stolen card numbers make many small purchases to find out which cards are still active. Typical signals are many transactions on the same card within minutes, small amounts, and a high decline rate. Related features: card_cnt_1m, card_cnt_1h, card_time_since_last. Recommended action: block the card temporarily and contact the cardholder.

## Account takeover

A criminal gains access to a genuine customer account and changes details or spends the balance. Typical signals are a new device or browser, a change of email or address shortly before a purchase, and spending that does not match the account history. Related features: DeviceType, DeviceInfo, card_amt_logz. Recommended action: require re-authentication from a known device and verify by a second channel.

## Stolen card used for high-value goods

A stolen card is used for a single large purchase of goods that are easy to resell. Typical signals are an amount far above the card's normal spending, a card with very little history, and a mismatch between purchaser and recipient details. Related features: TransactionAmt, card_n_prev, card_amt_logz, P_emaildomain, R_emaildomain. Recommended action: hold the order and request step-up verification before release.

## Email domain mismatch

The purchaser email domain differs from the recipient email domain. This is a weak signal on its own, because gift purchases are legitimate, but it becomes stronger when combined with a high amount or a new card. Related features: P_emaildomain, R_emaildomain. Recommended action: request identity verification before releasing the order.

## Fraud rings and shared infrastructure

Several cards or accounts share the same device, IP address or delivery address. A single device linked to many different cards is a strong ring indicator. Related signals: the number of distinct cards per device, and connected component size in the account graph. Recommended action: escalate the whole connected group to a senior analyst rather than treating each transaction alone.

## Friendly fraud and chargeback abuse

A genuine cardholder disputes a purchase they actually made. The transaction itself usually looks normal, so models score it low. It is mostly found through dispute history and not through transaction features, so a transaction model has limited power against it. Recommended action: collect delivery and authentication evidence and route to the disputes team.

## Elevated-risk product categories

Some product categories show a higher fraud rate in historical data. In this project's training period, product codes C and S had fraud rates well above the overall rate. A high-risk category is a reason for enhanced checks, not a reason to decline automatically.
