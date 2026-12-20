# KIA ASTRA 7.2 • when should an assistant remember?

Product and research design • 20 December 2026 • no application changes

**Recommendation.** Offer an admissions helpdesk a version-aware policy lookup tool. Keep the exact, editable session selection. Treat adaptive memory as a separate question about when a suggestion is worth showing. The useful outcome is fewer repeated questions without stale or unsupported answers.

[Evidence and forecasts](EVIDENCE.md) · [System behavior and alternatives](DECISIONS.md) · [7.1 measured results](../ASTRA71/reports/RESULTS.md)

## A real interaction

A counselor is comparing two programmes. They select Pune, undergraduate engineering, 2027 intake. For “When do I pay?” the screen shows the selected programme, a clearly labeled payment deadline, the approved quotation, the notice date and a page link. An application deadline must never substitute for a payment deadline.

The counselor changes to Mumbai. The old quote disappears immediately. If the Mumbai notice has been withdrawn, the screen says “I can’t verify a current payment deadline for this intake. Please check with admissions.” It shows a review option. No Pune deadline, guessed date or stale cached sentence is shown. A button creates a review request only when the institution has connected and acknowledged that workflow.

### What the screen should contain

| Area | User sees | Decision |
|---|---|---|
| Context bar | Campus · programme · intake · change · clear | Prefer explicit controls. Do not preselect a different campus based on similarity |
| Question | Free text and labeled choices for nearby meanings | Ask one specific clarification when the answer would change |
| Answer | Exact quoted span, effective date, revision and authorized page | Preserve exceptions and units. If the paragraph is ambiguous, withhold the answer |
| Memory control | Session only by default, visible remembered fields, forget | Shared desks start blank for each applicant |
| Review | Missing or conflicting source and a clear next action | Show a case number only after successful submission |

## Where it earns its place

| Setting | Actual user and job | Best first solution | Poor fit |
|---|---|---|---|
| Multi-campus admissions | Counselor switches between fee schedules, deadlines and document checklists | Explicit context bar plus approved notices and withdrawal handling | Institution without an owner for policy updates |
| IT helpdesk | Technician repeatedly identifies a device, operating system and software version | Exact device selection and version-filtered manuals | Inferring account access or performing privileged actions |
| Product support | Agent moves between product models and warranty years | Model selector and current handbook passages | Predicting warranty entitlement from memory |
| Research workspace | Researcher resumes a reading session | Editable project, preferred citation format and saved paper list | Treating remembered summaries as primary evidence |

Admissions is the strongest first fit because the existing KIA demo already exercises overlapping deadlines and change detection. The existing fixture has a single campus and static context. Multi-campus screens and live reviewer workflows are proposals.

## Why a customer might care

An institution with repeated questions, multiple concurrent intakes, frequent corrections and a named document owner is a plausible buyer. A single stable FAQ may be better served by a maintained page. A buyer already using effective enterprise search may only need a policy audit or evaluation service.

Preference memory and access-controlled knowledge search are established capabilities. See [Amazon Bedrock AgentCore preference memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/user-preference-memory-strategy.html) and [Microsoft Copilot Studio knowledge sources](https://learn.microsoft.com/en-us/microsoft-copilot-studio/knowledge-copilot-studio). KIA must prove its value through reliable withdrawal handling, correct scope and measurable reductions in repeated work.

### Value calculation

Monthly net hours = eligible lookups × average seconds saved / 3,600 − monthly review and maintenance hours. Count failed lookups, clarifications and escalations in average time. Do not double count reviewer time.

Illustration only. At 1,200 lookups per month, 30 seconds saved per lookup and three maintenance hours, the buyer saves seven hours monthly. A ₹5,000 monthly fee would require about ₹714 of value per saved hour to break even on time alone. At 300 lookups the same assumptions lose half an hour before fees. Two to four ₹5,000 clients would mean ₹10k–₹20k gross monthly revenue before expenses. No customer, willingness to pay or savings have been verified.

## Conditions for choosing the product

Compare the current manual process, a searchable handbook with explicit filters, and KIA with optional context suggestions on the same tasks. Counterbalance order and use different equivalent questions to reduce practice effects. Include withdrawn and contradictory notices. Measure correct task completion, time including review, wrong-context answers, repeated selections and reviewer minutes. Count the cost of keeping the catalog current.

Prefer the simplest option that delivers reliable answers and positive net value. If explicit filters perform equally well, keep those. If document maintenance dominates, offer source cleanup and review instead. If a responsible authority cannot approve current sources, limit the experience to document navigation with no official answer claims.
