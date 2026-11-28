# Fraud Investigation Policy (FICTIONAL, written for this portfolio project)

This document is an invented policy used to demonstrate retrieval-augmented investigation. It is not
a real bank policy and must not be presented as one.

### POL-1.1 Principles
- A human analyst makes every final decision. Automated systems only recommend.
- No payment is blocked or reversed by an automated system.
- Investigators use only the transaction and customer data needed for the case (data minimisation).
- Every finding must cite evidence; statements without evidence must not appear in a report.
- Step: Record who reviewed the case, when, and why the decision was taken.

### POL-2.1 Handling by risk category
- Low: approve with no action.
- Medium: request additional verification such as a one-time password or step-up authentication.
- High: route the case to a fraud analyst for manual review before further action.
- Critical: recommend a temporary hold and require analyst approval; the analyst decides.
- Step: Confirm the risk category against the stored model output before acting.

### POL-3.1 New device combined with an unusually large amount
Account takeover often shows a device the customer has never used and an amount far above their average.
- Step: Send a verification request to the customer's registered mobile number, not to any new contact detail.
- Step: Check whether the device was added to the account shortly before this payment.
- Step: Ask the customer to confirm the payment through the official app.

### POL-3.2 New payee with a large transfer
Customers tricked by impersonation scams usually pay a payee they have never paid before.
- Step: Contact the customer on the registered number and ask whether they know the payee.
- Step: Ask whether anyone asked them to approve a collect request or share a code.
- Step: Check whether the payee received other unusual payments from different customers.

### POL-3.3 Burst of rapid transactions
Many payments within minutes can indicate automated testing or a compromised account.
- Step: Review the transactions in the last hour for the same customer together, not one by one.
- Step: Check whether amounts are small and payees differ each time.
- Step: Request step-up authentication before further payments are approved.

### POL-3.4 Payment from a new city or location
Travel is common and is not suspicious on its own.
- Step: Compare the city with recent customer activity and with the device used.
- Step: Treat a new city as weak evidence unless it appears with a new device or a large amount.

### POL-3.5 Night-time activity
- Step: Compare the time with the customer's usual hours before treating night activity as unusual.
- Night-time activity alone is weak evidence.

### POL-3.6 Customers with little history
A new customer has no reliable baseline, so behavioural signals are weaker.
- Step: Rely less on spending comparisons and more on verification with the customer.
- Step: Record that the baseline was limited when documenting the decision.

### POL-4.1 Escalation
- Escalate to a senior analyst when several strong indicators appear together, such as a new device,
  a new payee, a large amount and a burst of transactions.
- Escalate when the customer reports they did not authorise the payment.
- Step: Document the evidence that led to escalation.

### POL-5.1 False positives and customer contact
- Do not explain detection rules or model details to customers.
- Treat a customer confirmation of a genuine payment as a false positive and record it.
- Step: Mark the case as a false positive so the label can be used to improve the model.

### POL-6.1 Documentation
- Every report states the model estimate, the evidence considered, evidence that reduces concern,
  the recommended action, and the limits of the analysis.
- Step: State clearly that the model output is an estimate and not a finding of fraud.

### POL-7.1 Privacy and access
- Reports mask customer, payee and device identifiers.
- Identifiers are not sent to external language-model services in full.
- Step: Access to full identifiers requires analyst authorisation.
