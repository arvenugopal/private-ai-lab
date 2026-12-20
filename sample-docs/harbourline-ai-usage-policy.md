# Harbourline Bank AI usage policy (fictional sample)

This is a made-up policy for a made-up bank. It exists only to demo the lab.

## Scope
This policy covers every large language model used by Harbourline staff, whether hosted
by a vendor or run on Harbourline hardware.

## Data classes
Public and Internal data may be used with approved vendor models.
Confidential data, including customer names, account numbers and transaction history,
may only be processed by models running on Harbourline-controlled hardware with no
outbound network access.
Restricted data, such as authentication secrets and card numbers, must never be sent to
any language model.

## Retention
Prompts and model outputs are kept for 30 days for audit, then deleted automatically.
Vector indexes built from Confidential documents are rebuilt every quarter and the old
index is destroyed.

## Approvals
A new model may go into production only after the Chief Information Security Officer
signs the model risk assessment. The assessment must include an evaluation on at least
200 test questions with a grounded-answer rate of 95 percent or higher.

## Incidents
Any suspected leak of Confidential data through a model must be reported to the
security operations centre within 2 hours.
