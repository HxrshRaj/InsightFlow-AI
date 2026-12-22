# Responsible-AI note: what this scorecard would mean in production

The model in `credit.py` is a teaching-size scorecard (1,000 loans, Germany, 1990s). It must not be used for real decisions.
This note lists what the audit found and what a lender or payments company would still have to do.

## What the audit found (20 random splits, mean ± std)

- **Age.** Age is not an input, yet good customers aged 25 or under are approved less often than older good customers:
  the equal-opportunity gap is **−0.118 ± 0.097**. Their scores are also less well calibrated (ECE 0.130 vs 0.049), and the
  model is too optimistic about them (predicted minus observed repayment **+0.088 ± 0.057**). Younger applicants do default more in
  this sample (repayment rate 16 points lower), so two fairness goals pull apart: raising their approvals to equalise true-positive
  rates would add risk to a group whose risk the model already understates.
- **Mitigation did not reliably help.** Group thresholds chosen on validation moved the average gap to +0.037, but its spread across
  splits grew (std 0.147) and the typical absolute gap barely changed (0.134 to 0.122), while cost rose from 0.544 to 0.581.
  With about 58 young applicants per test split there is not enough data to tune a threshold per group.
- **Sex.** The gap by sex is small (−0.005 ± 0.050), **but this number should not be trusted**. Grömping (2019), "South German Credit
  Data: Correcting a Widely Used Data Set", shows that the published code table is wrong and that the `personal_status` field cannot
  separate men from women. It is reported here only because many tutorials audit it without saying so.

## Before anything like this could go live

1. **Legal basis.** Using group-specific thresholds means treating people differently by a protected attribute. That can be unlawful even
   when the aim is fairness, and the rules differ by country (for example ECOA in the US; the EU AI Act lists credit scoring of
   individuals as high-risk). This is a question for counsel, not for a data scientist.
2. **Reasons.** Declined applicants need specific, true reasons. Scorecard points give these directly. SHAP values on a boosted model
   explain the model, not the applicant's situation, and need review before they become customer-facing text.
3. **Rejected applicants are missing.** The data only holds loans that were granted, so error rates for people who would have been
   declined are unknown. The same applies to blocked payments in the fraud model: blocking hides whether the payment was good.
4. **Human review and appeal.** Automatic declines near the threshold should go to a person who can overrule the model, and every
   override should be logged and studied.
5. **Monitoring by group.** Drift checks (`drift.py`) should run per group as well as overall, together with approval rate, calibration
   and appeal outcomes, with an owner and a rollback plan.
6. **Fraud has a fairness side too.** A false positive blocks a real person's money. The cost model in `threshold.py` prices that at a few
   euros. For someone who needs the payment that day the harm is larger, so the threshold should not be set by average cost alone.
