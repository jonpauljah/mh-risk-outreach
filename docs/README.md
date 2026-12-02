# Documentation

Start with [getting started](../getting-started.md) to install dependencies and
run the current application and baseline test.

| Folder | What you will find |
| --- | --- |
| [Architecture](architecture/README.md) | Index of architecture drafts currently maintained in Milestone 1 |
| [Milestone 1](milestone-1/README.md) | Dataset details, ETL rules, architecture decisions, and deliverable verification |
| [Milestone 3](milestone-3/README.md) | Outreach workflow, architecture, [user guide](milestone-3/user-guide.md), [demo script](milestone-3/demo-script.md), [verification results](milestone-3/verification.md), and [open decisions and limitations](milestone-3/limitations-and-decisions.md) |
| [ML spec](ml-spec.md) | The risk-scoring model: design, the extensible model framework, training/evaluation, and measured results |
| [Risk scoring](risk-scoring.md) | Operational worklist, per-model comparison tables, versioned risk bands, SHAP explanations, and independent safety review |
| [Dependencies](dependencies/README.md) | Runtime and development tools, commands, and dependency changes |
| [Hooks](hooks/README.md) | Setup and use of the local pre-push checks |

The application imports survey data, evaluates three models, publishes an
operational outreach worklist, and supports manager-selected outreach cases,
reassessment, and read-only history. Case managers should start with the
[Milestone 3 user guide](milestone-3/user-guide.md).
