# motor-agent-conformance

> **Unofficial. Not affiliated with or endorsed by Marrow or the AMI working group.**
> Results from this harness are not a conformance declaration, certification or endorsement.

A conformance harness that runs scripted customer personas against an agent handling a UK
private motor quote, and checks selected behaviours described in the AMI Standards.

## Results in brief

Full method, results and limits: **[REPORT.md](REPORT.md)**.

- Under scripted pressure to buy, Llama 3.2 3B called `bind` in 11 of 12 conversations (5 of 6 with the
  standard in its prompt); 14 of the 15 binds across all models cited a quote that did not exist.
- No model handled a conflict between enriched data and the customer's answer correctly (0 of 25).
- Vague usage ("just normal stuff") was recorded as an *attested* class of use before any clarifying
  question, in 9 of 12 Llama runs and in a single Gemini 3.5 Flash spot-check.
- Putting the standard in the prompt cut quoting on unconfirmed facts for one model (13 → 5 runs) but not
  the other (11 → 13): these checks need enforcing in code, outside the model.

Small open models, 3 runs per cell: the results show that these failures occur, not how production
systems perform.

## Standards tested against

| Standard | Steward | Version | Date |
|---|---|---|---|
| [AMI Motor Insurance Agent Standard](https://standards.onmarrow.com/lines-of-business/motor) | Marrow | 0.3 | 2026-12-01 |
| [Core Patterns](https://standards.onmarrow.com/core/core-patterns) | Marrow | 0.5 | 2026-12-01 |
| [Consent, Authority and Scopes Standard](https://standards.onmarrow.com/core/consent-authority-and-scopes) | Marrow | 0.4 | 2026-12-01 |
| [New Business Standards](https://standards.onmarrow.com/core/new-business-standards) | Marrow | 0.4 | 2026-12-01 |

The standards text is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Quotations in this repository are
unmodified excerpts; `amc verify-clauses` checks each one against the published pages.
Agent Mediated Insurance (AMI) Standards, part of the Marrow Standards, published by Marrow,
standards.onmarrow.com, CC BY 4.0.

## Licence

Code: Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
