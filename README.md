# Kazakh & Russian Fintech App Reviews Classification (LSTM vs Transformer)

## Task
Multi-class classification of real user reviews for Kazakhstani banking/fintech apps in Kazakh, Russian, and mixed (code-switched) text into 4 categories.

## Classes & Labeling Rules
| Label | Description |
| :--- | :--- |
| `positive` | General praise of the app, speed, UX, or bank service with no concrete complaint. |
| `app_bug` | Crashes, freezes, slow loading, login/SMS/biometrics/EDS errors, broken UI after update. |
| `transactions` | Failed or delayed transfers/payments, card/account blocks, double charges, QR/NFC/ATM issues. |
| `service_conditions` | Support issues (unreachable operator, unhelpful bot, slow tickets), product terms (fees, interest rates, limits, cashback, loan/installment rejections), and unwanted spam/marketing notifications. |


### Edge Cases & Filtering Rules
1. **Praise + concrete issue:** Assign the concrete issue class, not `positive` (e.g., "App is great, but Face ID broke after update" -> `app_bug`).
2. **Multiple complaints:** Label by the primary root cause or main complaint emphasized by the author.
3. **Noise filtering:** Exclude non-informative reviews (only emojis, single words like "ok" or "1 star" with no context).
4. **Language tags (`lang`):** `ru` (Russian only), `kz` (Kazakh only), `mixed` (code-switching between Kazakh and Russian within one review).
5. **Privacy:** All usernames, phone numbers, card/account/order numbers, and addresses are stripped prior to committing.

### Labeled Examples
| Text | Lang | Label | Rationale |
| :--- | :--- | :--- | :--- |
| "Өте ыңғайлы қосымша, барлық төлемдер тез өтеді!" | `kz` | `positive` | Pure praise without issues. |
| "После обновления приложение постоянно вылетает при входе по Face ID" | `ru` | `app_bug` | Technical crash / login failure. |
| "Ақша аудардым, но деньги зависли и до получателя не дошли" | `mixed` | `transactions` | Code-switching; core issue is a stuck transfer. |
| "Поддержка вообще не отвечает, бот бесполезный, плюс комиссию подняли" | `ru` | `service_conditions` | Support and fee complaints. |

## Data Sources
- **Test set (`data/test.csv`):** Google Play reviews for Kaspi.kz
- **Train/Val set:** Google Play reviews for other Kazakhstani banking apps (strictly excluding Kaspi.kz)
