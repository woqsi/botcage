# Release train

Planned releases are staged privately ahead of time, and go public on their day without anyone at a laptop. Design and reviews: woqsi/ops#113.

## The rule
Everything is prepared and checked in the private repo `woqsi/botcage-staging`. The scheduled step in this repo builds nothing and tests nothing. It only checks, then makes things public.

Staging uses its own name. Nothing is ever created, reserved or uploaded under a real name ahead of time.

## Ahead of the day (staging, private)
1. **Make the release commit** with `python .github/scripts/release_train.py recut --base <base> --gated <gated> --version X.Y.Z --package botcage`. The result:
   - one parent, the base: public `main` now, or the previous staged release;
   - the gated commit's code, byte for byte;
   - the base's `.github`.

   Push it to staging as tag `staged/vX.Y.Z`, and to staging `main`.
2. **Put the release in `release-train.json` on staging branch `train`**, with:
   - `commit`, `gated_commit`, `gate` (the QA record);
   - `day` (days after D0) and `not_before` (IST);
   - `move_tags`.

   Notes go in `release-notes/vX.Y.Z.md`.
3. **Run "Stage" in staging** (Actions, `version`). It checks the commit, runs CI on that exact commit, builds the wheel and sdist once, installs the wheel, and attaches notes and files to the private release `staged/vX.Y.Z`. It prints their SHA-256.
4. **Pin the SHA-256 values** in the manifest. Then Akhil approves: he sets this repo's variable `RELEASE_TRAIN_MANIFEST_SHA256` to the manifest's SHA-256.

## On the day (this repo)
- **12:05 IST: preflight.** Today's release is checked as if its slot had come. If anything is wrong, the run goes red.
- **From 18:45 IST:** the same checks again, then:
  1. `main` (fast-forward) and the tag go out in one atomic push;
  2. **exactly** the staged files go to PyPI (Trusted Publishing);
  3. the GitHub Release is published with the staged notes and files;
  4. `v0` moves forward;
  5. public CI starts on `main`.

  It does one release per run. A re-run resumes from the first step not done.

## It refuses (red run, nothing public) when
- the manifest isn't the approved one;
- `LAUNCH_D0` isn't the day the D0 version reached PyPI;
- the staged tag moved;
- the commit isn't a clean re-cut of the gated commit;
- staging CI on it isn't green;
- the version doesn't match;
- a file's SHA-256 doesn't match;
- the notes still hold draft markers or unpinned links;
- `main` moved, so the push wouldn't be a fast-forward;
- the slot was missed;
- a newer version is already out.

## Switches (Settings → Secrets and variables → Actions)

| Name | What it does |
|---|---|
| `LAUNCH_D0` (variable) | The D0 date, `YYYY-MM-DD`. Half of Akhil's go. |
| `RELEASE_TRAIN_MANIFEST_SHA256` (variable) | The approved manifest's SHA-256. The other half of the go. |
| `RELEASE_TRAIN_HOLD` (variable) | Any text pauses the train. To stop a run that has started, cancel it in the Actions tab. |
| `MANUAL_RELEASE` (variable) | A tag such as `v0.2.1`. A GitHub release published by hand uploads to PyPI only for this tag. |
| `STAGING_TOKEN` (secret) | Fine-grained and read-only (Contents and Actions) on the staging repo. |

## Dry runs
Actions → Publish → Run workflow. `dry_run` is ticked by default. Use `preflight`, `now`, `d0` and `pretend_unpublished` to rehearse.

The planner's tests: `python -m pytest -q .github/scripts`.
