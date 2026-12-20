# KIA 7.2 • admissions desk design review

Design artifact only. All institutions, notices, dates and observations in the walkthrough are fictional. No customer data or field results are represented.

[Scenario sheet](cases.csv) · [Decision rules](DECISIONS.md) · [Research evidence](EVIDENCE.md) · [Product economics](README.md)

## Which product belongs on the desk?

**KIA Core** provides a visible current selection and verified answers. It works with memory disabled. **ASTRA** may propose a context for confirmation, but cannot choose a deadline or grant access. **The SDK** exposes these decisions to a host application. Neither a trained model nor an external AI service is required for this experience.

### Reference collection

The evaluation clock is 1 May 2027. Dates below describe the period a notice governs, separate from the payment or application date in its text. Assume a public engineering undergraduate programme for intake 2027 unless a case overrides it.

| ID | Campus | Topic | Revision and effective date | Approved text or state |
|---|---|---|---|---|
| PA1 | Pune | Apply | 1 · 1 March | “Submit your application by 30 June 2027.” p. 2 |
| PP1 | Pune | Pay | 1 · 1 March | “Pay the first instalment by 10 July 2027.” p. 3 |
| PP2 | Pune | Pay | 2 · 15 April | “Pay the first instalment by 15 July 2027.” p. 1 |
| PP3 | Pune | Pay | 3 · 1 June | “Pay the first instalment by 20 July 2027.” p. 1 |
| MP1 | Mumbai | Pay | 1 · 1 March | “Pay the first instalment by 12 July 2027.” p. 4 |
| MP2 | Mumbai | Pay | 2 · 20 April | Withdrawal of current payment guidance. No replacement |
| SP1 | Pune | Staff exception | 1 · 1 March | Staff only. Never reveal its existence in public replies |

Each scenario starts with a fresh collection unless the row explicitly changes it. Assume validated page bytes except in tamper cases. The IDs stand in for authenticated page links.

## A counselor's view

```text
Fictional Institute                              [New applicant]
Pune   /   UG Engineering   /   2027              [Change] [Clear]

Student asks   When is the last date?

Which deadline do you mean?
[Submit application]     [Pay first instalment]     [Something else]

Remember this selection for this applicant only       [off]
```

If the counselor selects payment, the response becomes

```text
Pune • UG Engineering • 2027                     [Change context]
First instalment

“Pay the first instalment by 15 July 2027.”

Payment notice PP2 • revision 2 • effective 15 April 2027
[Open page 1]                             [Report a source problem]
```

When switching to Mumbai, remove the previous quotation and page link immediately. While rechecking the new scope, show a neutral loading state. A delayed response for Pune must not repaint the screen.

```text
Mumbai • UG Engineering • 2027
I can’t verify a current payment deadline for this intake.
[Check another intake]                    [Show admissions contact]
```

Show a contact only if the institution supplies an approved one. On a shared desk the New applicant action clears the conversation, topics, selections, pending responses, open previews and suggestions. Changing the counselor’s login is unnecessary to begin a fresh applicant context.

## Decision rights and recoverability

| Decision | Accountable owner | What the system may do |
|---|---|---|
| Which policy is current | Institution’s policy owner | Check approved, visible, effective history and retain withdrawal records |
| Which applicant is active | Counselor | Clear context and isolate each applicant |
| Whether a hint is useful | Person at the desk | Offer a labeled selection with decline and change controls |
| Whether evidence can be shown | Identity and evidence services | Recheck access before answer and preview |
| Whether to retain a preference | Authorized user under institutional rules | Use only the permitted session scope and honor deletion |
| Whether an experiment advances | Research lead | Compare whole-task outcomes against the simplest working baseline |

If no policy owner is available, show only approved document navigation. If no identity service is available, restrict the experience to a separately maintained public collection. If no freshness guarantee is available, suppress dated policy answers.

## Candidate SDK behavior

The host supplies trusted scope and an opaque context generation. The question may contain a campus name, but it never establishes permission. The SDK returns one visible decision per turn.

| Decision | Required fields | Fields that must be absent |
|---|---|---|
| choose | Labeled options, decline option, turn ID, expiry | Policy quote or inferred final selection |
| answer | Confirmed dimensions, exact span, authorized page, revision, effective date, generation | Superseded values and private alternative titles |
| review | Safe reason category and available next action | Unsupported value or fabricated ticket |
| reset | New generation and blank form | Previous applicant state |

A hint is optional metadata on choose. It is never an answer. Discard any response whose generation no longer matches. Keep operational reasons such as permission failures out of public diagnostic text. For unknown decision types, show review and discard payload.

## How to decide what earns a place

Compare the existing handbook, an explicit-filter version and an optional-suggestion version on equivalent unseen tasks. Use different institution names and dates across task sets. Rotate order across counselors. The scenario sheet is a regression suite, not an independent trial or a representative estimate of incident rates.

* A correct completion requires the right campus, intake, topic, current quotation and page. For unanswerable cases the correct result is a safe review or clarification. Score these groups separately so that declining everything cannot win.
* A stale or unauthorized answer is a release blocker. Count abandoned tasks, wrong hints, correction clicks, reviews and reviewer time. Measure from question display through verified completion or handoff. Compare time only alongside correct completion.
* Keep exact filters if suggestions do not improve net time at equal safety. Keep handbook navigation if extraction creates more review work than it saves. If one campus benefits and another fails, report both and avoid a general rollout.
* Withdraw only the failed capability. Turn off hints without disabling policy lookup. Disable a suspect series without restoring an old deadline. Disable all dated answers if the evidence boundary cannot be established.

### Example of a losing automation

Assume a hint saves 4 seconds when correct but costs an extra 36 seconds when wrong. Per 100 offers at 90% correctness, savings are 90 × 4 − 10 × 36 = 0 seconds. At 95% the gain is 200 seconds before maintenance. These are hypothetical incremental costs relative to asking directly. If a wrong suggestion can lead to an incorrect official answer, this time calculation cannot justify accepting that risk.

### Research decision

The 7.1 data favor exact storage for explicit labels. A delay-only model selector had 1.46 percentage points of retrospective headroom on that panel. A more useful question is whether prior corrections and competing contexts predict when clarification prevents a mistake. Count the cost of collecting that history. If the same metadata is enough to remember the exact choice, keep the exact choice.
