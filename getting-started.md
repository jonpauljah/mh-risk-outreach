# Getting started

## Quick start (fresh computer)

You need Git and [uv](https://docs.astral.sh/uv/). uv installs the pinned
Python 3.12 and every dependency from `uv.lock`. Run every command from the
project root: the database (`patients.db`) and the trained models
(`artifacts/`) are created in the current folder, and neither is committed to
Git.

```bash
# 1. Install uv (once). macOS / Linux / Git Bash:
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows PowerShell instead:
#   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# Restart the terminal afterwards.

# 2. Get the code and install dependencies.
git clone https://github.com/jonpauljah/mh-risk-outreach.git
cd mh-risk-outreach
uv sync

# 3. Import the 10,000 survey records into SQLite.
uv run python -m mh_risk_outreach.etl.pipeline

# 4. Train the three models.
uv run python -m mh_risk_outreach.models.train --model logistic_regression
uv run python -m mh_risk_outreach.models.train --model random_forest
uv run python -m mh_risk_outreach.models.train --model xgboost

# 5. Publish the operational outreach worklist (2,000 held-out members).
uv run python -m mh_risk_outreach.scoring --operational

# 6. Optional: score all three models for the Risk scoring comparison page.
uv run python -m mh_risk_outreach.scoring --model all

# 7. Open the app in the browser (http://localhost:8501).
uv run mh-risk-outreach
```

Steps 3–5 took about 30 seconds on the reference laptop. Step 6 took about
3.5 minutes, mostly for Random Forest explanations. On a new computer,
`uv sync` also downloads the dependencies first. See
[observed runtimes](docs/milestone-3/verification.md#observed-runtimes).

In the app, open **Outreach Management** from the sidebar. The
[case manager user guide](docs/milestone-3/user-guide.md) explains each screen,
and the [demo script](docs/milestone-3/demo-script.md) walks through the full
case lifecycle. The numbered steps below explain each command in detail.

## Step-by-step setup

1. Install uv:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On Windows PowerShell, run
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   instead. Restart your terminal so the `uv` command is available.

2. Open the project folder:

   ```bash
   cd /path/to/mh-risk-outreach
   ```

   Replace the path with your local project's location.

3. Install the project and its dependencies from `pyproject.toml`:

   ```bash
   uv sync
   ```

   uv automatically creates `.venv` and uses `uv.lock` to select dependency versions. Project and development dependencies share this environment, and development dependencies are included by default.

   If you need to install Python, follow the [Python installation guide](https://www.python.org/about/gettingstarted/) and install Python 3.12, the version configured for this project.

4. Run the project:

   Run with project dependencies, excluding the development dependency group:

   ```bash
   uv run --no-dev mh-risk-outreach
   ```

   Run with both project and development dependencies available:

   ```bash
   uv run mh-risk-outreach
   ```

   You do not need to activate the virtual environment. `uv run mh-risk-outreach`
   launches the Streamlit display.

   First import the dataset into SQLite, then open the display:

   ```bash
   uv run python -m mh_risk_outreach.etl.pipeline
   uv run mh-risk-outreach
   ```

   The import initializes an empty `patients` table. If it already contains
   rows, the import reports a skip before reading the CSV and preserves the
   stored patients and related history.

   The second command is equivalent to
   `uv run streamlit run src/mh_risk_outreach/ui/app.py`. The display reads from
   `patients.db`; if it is empty, the page explains how to populate it.

5. Train and evaluate the risk models:

   With the database populated (step 4), train a model. It fits on the training
   split, evaluates on the held-out split, prints a report comparing it to the
   majority baseline, saves the fitted model under
   `artifacts/<name>/versions/<version>/`, and writes the metrics to a results
   table named after the model. The commands below train each model in turn.

   ```bash
   uv run python -m mh_risk_outreach.models.train --model logistic_regression
   uv run python -m mh_risk_outreach.models.train --model random_forest
   uv run python -m mh_risk_outreach.models.train --model xgboost
   ```

   Omit `--model` to train the default (logistic regression). See the
   [ML spec](docs/ml-spec.md) for the model framework, the metric definitions,
   and the measured results. Retrain each model you intend to score if its
   saved artifact predates the versioned band metadata. The Risk scoring page
   offers **Train** for outdated models. The current models use 33 source
   features and 42 prepared columns, with safety flags reviewed separately.
   The Model evaluation page compares all three on the held-out set and its
   unflagged subset, including positive labels among the top 100 unflagged
   members for each model.

6. Score members and build the outreach worklist:

   SQLite retains all 10,000 imported members. The 8,000 training members
   supply model fitting, risk bands, and SHAP background. The original 2,000
   held-out members supply model evaluation and make up the fixed operational
   population. Operational scoring refreshes those 2,000 members and outreach
   uses a separately configured shared capacity K.

   ```bash
   uv run python -m mh_risk_outreach.scoring --operational
   ```

   This replaces the SQLite `operational_scores` worklist. Logistic regression
   is the default. Set `MH_RISK_OUTREACH_OPERATIONAL_MODEL` before running
   to select a different trained model, for example `random_forest`. Each row
   includes the model version, score, model-derived band and SHAP explanation,
   safety-review status, and contact rank. Members requiring safety review
   come first, followed by descending scores compared at 10 decimal places
   and ascending IDs to resolve ties.

   For an existing database, run a read-only scope and history audit.

   ```bash
   uv run python -m mh_risk_outreach.scoring --audit-operational
   ```

   If the audit reports an old or mismatched worklist, rerun `--operational`.
   Review any out-of-scope history reported by the audit. See the
   [recovery procedure](docs/risk-scoring.md#recovering-an-existing-database).

   Use `--model` to score comparison models separately.

   ```bash
   uv run python -m mh_risk_outreach.scoring --model logistic_regression
   uv run python -m mh_risk_outreach.scoring --model all
   ```

   These commands default to the held-out members and write the corresponding
   `<model>_scores` tables. Add `--scope all` to compare over every stored
   member. On the Risk scoring page, **Run** replaces the selected models'
   held-out scores and displays the saved rows. Rerun scoring to refresh
   comparison tables written by earlier versions. **Reset** clears the page
   display and leaves the SQLite tables available. See
   [Risk scoring](docs/risk-scoring.md).

   An import cannot replace or reset an existing dataset. Reimporting the same
   data is safe and skips; the prototype has no dataset reset or replacement
   workflow.

7. Open **Outreach Management** from the Streamlit sidebar.

   **Safety Review** shows unreviewed concerns at any risk band, including
   when standard capacity is full. A concern can remain visible while its
   current assessment awaits scoring or the member has an active case.
   **Standard Outreach** lists eligible members in contact order within the
   remaining slots. Each eligible row shows the recommended action and its
   explanation alongside the model score and band.

   Select the member IDs in a worklist and click **Create Outreach Cases**.
   Each selected member gets one Pending case if the batch succeeds. If the
   worklist changed during review, use the refreshed queue to make a new
   selection. **Active Cases** lists Pending and Accepted cases. Select a case
   and choose **Update Case** to review the recommendation and its assessment.

   - **Pending.** Choose the original recommendation or another supported action,
     then click **Accept Case**. Enter a justification for an alternative. The
     accepted action and original recommendation are both kept in SQLite.
   - **Accepted.** Choose **Not reached**, **Reached — declined**,
     **Reached — engaged**, or **Referral completed**, then click **Save Outcome**.
     Reopen the case and click **Complete Case** when the saved outcome is final.
     Completion removes the case from the active list, releases its capacity
     slot, and keeps the record in member history.

   Each successful update returns to the refreshed active list. Use
   **Refresh outreach** to reload changes made in another session.

   The prototype's default shared capacity is 100 active cases. Set
   `MH_RISK_OUTREACH_CAPACITY` before launching Streamlit to use a different
   nonnegative limit. Pending and Accepted cases from either queue count
   toward K. Eligible safety cases can still be created at that limit.

8. Click **Reassess Member** in Outreach Management and look up the exact
   Member ID. The first outreach case must already have saved a baseline.
   You can also look up members whose cases have been completed.

   Review the saved inputs, enter the updated survey responses, and click
   **Save Operational Reassessment**. The app recalculates the score, band,
   contact rank, SHAP explanation, and recommendation before saving. If
   operational scores are unavailable or outdated, rerun step 6 and review
   the member again.

   After a save, the **Risk change** summary compares the previous and saved
   assessments: the new risk score with its change from the previous score,
   the new band and rank with the previous values, the recommended action
   before and after, and the survey responses that changed. Expand **All
   assessment fields (before and after)** for unchanged responses and the
   model version and cohort used for scoring. Contact rank is relative to
   each recorded cohort.
   Reopen the member to compare the current and preceding assessments.
   A qualifying reassessment can make a member eligible for a later case.
   Creating that case still requires a separate manager action.

   **Demo preview** offers three editable synthetic scenarios
   (**Low social support**, **Work stress**, and **Sleep difficulty**).
   Demo edits stay in the preview. Returning to manual entry reloads the
   saved responses.

9. Open the **History & Reporting** tab in Outreach Management. It is
   read-only and has three views:

   - **Overview** shows the number of completed cases, the count for each
     recorded outcome, manual reassessments, completed cases without a later
     reassessment, and the ten most recent completions.
   - **Completed Cases** searches completed cases by Member ID, Case ID, or
     recorded outcome. Choose a result to see the original recommendation,
     accepted action, override justification, outcome, originating
     assessment, and next reassessment.
   - **Member History & Comparison** looks up an exact Member ID and lists
     every case and assessment for that member, with each score's change from
     the previous assessment. It compares the baseline with a later
     assessment in the same **Risk change** summary and lists the survey
     responses that changed.

   A recorded outcome describes the outreach contact only. It does not show
   that engagement succeeded or that risk changed. When no reassessment
   follows a case, the tab says so and shows no later score. Reports open
   SQLite read-only, so viewing them never changes stored records.

10. Run the baseline test:

    ```bash
    uv run pytest
    ```

    The suite includes `tests/integration`, which imports the full 10,000-row
    dataset, trains the models, and runs the complete outreach lifecycle and a
    Streamlit walkthrough in temporary folders. It never touches your
    `patients.db` or `artifacts/`. Run only those checks, or skip them for a
    quicker unit run:

    ```bash
    uv run pytest tests/integration
    uv run pytest -m "not integration"
    ```

    The pre-push hook runs the test suite without coverage to keep routine checks
    lightweight. Generate coverage reports manually when needed:

    ```bash
    uv run pytest --cov=mh_risk_outreach --cov-report=term-missing --cov-report=html
    ```

    The suite includes a test that `main()` launches the Streamlit display.
    See [project structure](docs/milestone-1/project-structure.md) for module responsibilities.

    See [development dependency commands](docs/dependencies/dev-dependencies.md#local-commands) for linting, formatting, type checking, and testing.

11. Initialize the pre-push hooks:

    ```bash
    uv run prek install --hook-type pre-push
    ```

    Each contributor must run this once in their checkout, including after a
    fresh clone. The hooks run the configured checks before `git push`.
    Verify the setup by running:

    ```bash
    uv run prek run --all-files --hook-stage pre-push
    ```

    See the [hook setup guide](docs/hooks/README.md) for details and troubleshooting.
