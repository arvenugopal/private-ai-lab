# Harbourline private inference capacity plan (fictional sample)

Made-up numbers for a made-up bank, used only to demo the lab.

## Current state
The pilot runs on 12 Apple Silicon laptops used by the architecture team. Each runs an
8B open-weight model locally for drafting and document search.

## Target state for 2027
A shared inference cluster of 2 servers, each with 8 GPUs, in the Singapore data centre.
Expected load is 400 concurrent users at peak, with a latency target of under 2 seconds
to the first token.

## Budget
The approved capital budget is SGD 1.8 million, released in two tranches: 60 percent in
Q1 2027 and 40 percent in Q3 2027.

## Exit criteria for the pilot
The pilot ends when the grounded-answer rate on the evaluation set stays above 95 percent
for four consecutive weeks.
