# Feature Glossary (FraudLens)

This glossary explains the model features. Where the original dataset masks the meaning of a column, this document says so and does not invent a meaning.

## Transaction features

### TransactionAmt
The transaction amount in US dollars. Larger amounts raise the cost of a missed fraud, and unusually large amounts relative to a card's history raise risk.

### ProductCD
A code for the product category of the transaction. The values are W, C, S, H and R. The dataset does not disclose what each letter stands for. In this project's training period, C and S had higher fraud rates than the overall rate.

### card1 to card6
Card attributes. card4 is the card network (for example visa or mastercard) and card6 is the card type (debit or credit). card1, card2, card3 and card5 are masked card attributes. A combination of card1, card2, card3, card5 and addr1 is used in this project as a proxy for a card identity, which is a heuristic and can mix different cardholders.

### addr1 and addr2
Billing address attributes. The dataset masks their exact meaning.

### P_emaildomain and R_emaildomain
The email domain of the purchaser and of the recipient. A mismatch between the two, or a domain with a historically elevated fraud rate, can raise risk.

### DeviceType and DeviceInfo
The device class (desktop or mobile) and a device description. Missing device information on a mobile device is treated as a weak anomaly signal.

## Masked groups from the original dataset

### C1 to C14
Count-style features. The dataset providers describe them as counting things such as the number of addresses associated with a card, but do not publish exact definitions for each column. They rank among the strongest features in this project's SHAP analysis.

### D1 to D15
Time-delta style features, such as days between events. Exact definitions are not published.

### M1 to M9
Match flags, for example whether names or addresses match. Exact definitions are not published.

### V1 to V339
Engineered features created by the data provider. They are anonymised, so an analyst cannot read a business meaning from them. When a V feature appears in an explanation, say that it is an anonymised engineered signal.

## Features built in this project

### card_n_prev
The number of earlier transactions seen for the proxy card identity. A low value means a new or rarely seen card.

### card_time_since_last
Seconds since the previous transaction on the same proxy card. A very small value suggests a burst of activity.

### card_cnt_1m, card_cnt_1h, card_cnt_24h
The number of earlier transactions on the same proxy card within the last minute, hour and 24 hours. They count only earlier transactions, never later ones.

### card_amt_logz
How unusual the log of this amount is compared with the log amounts of the card's earlier transactions, expressed as a z-score. It is missing for cards with fewer than two earlier transactions.

## Explanation terms

### SHAP value
A number showing how much a feature pushed the model's score up or down for one transaction, in log-odds. A positive value raises risk and a negative value lowers it. It describes what the model used, not what caused the fraud.
