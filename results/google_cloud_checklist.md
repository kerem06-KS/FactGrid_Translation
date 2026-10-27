# Google Cloud Translation API — what to verify before enabling anything

This is the checklist from the approved plan: confirm these with Google's
own current docs/console before enabling billing, since allowances and
pricing change and should not be assumed. Do this with your team first.

## 1. Confirm the free allowance (don't assume 500,000 characters/month)
- Go to the [Cloud Translation pricing page](https://cloud.google.com/translate/pricing) and check:
  - the current free-tier character allowance for the **Basic (v2) API** specifically (NMT vs Basic may differ)
  - whether the free tier is per project, per billing account, or per organization
  - whether it resets monthly or is a one-time trial credit
- Note: our budget guard in code defaults to a conservative 350,000 chars/month regardless of what the free tier turns out to be — but confirm the real number so we know how much margin that leaves.

## 2. Confirm billing requirements
- Translation API requires a billing account linked to the project even to use the free tier — confirm this is still true.
- Check whether a new Google Cloud account still gets the ~$300 initial free-trial credit (separate from the Translation API's own free tier), and whether that credit auto-expires or auto-converts to a paid account after some number of days — we don't want surprise charges after a trial window closes.

## 3. Set up budget controls (in the Cloud Console, before any real use)
- **Budget alert**: Billing → Budgets & alerts → create a budget (e.g. $1 or $5) with email alerts at 50%/90%/100%. This *notifies* but does not stop spending by itself.
- **Quota cap** (the actual stop): APIs & Services → Cloud Translation API → Quotas. Set a daily characters-translated quota (e.g. enough for ~20,000 chars/day, well under the monthly budget) so a bug or runaway loop can't blow through the whole month in one run.
- Confirm there isn't a minimum delay between changing a quota and it taking effect (some quota changes are not instant).

## 4. API key setup
- APIs & Services → Credentials → Create API key.
- Restrict the key to "Cloud Translation API" only (API restrictions), and ideally also restrict by IP if practical.
- Store it as `GOOGLE_TRANSLATE_API_KEY` in a git-ignored `.env` file in the repo root (never commit it — `.env` is already in `.gitignore`).

## 5. What we'll actually send
- Planned usage: FLORES devtest both directions (~1012 sentences, roughly 150-200k characters total) + up to ~300-500 verified AKT pairs both directions (roughly 80-150k characters) + a small smoke-test sample. All comfortably under the 350k/month code-side budget guard, assuming the real free tier is at least that large — which step 1 confirms.
- Only evaluation sentences are ever sent, never whole files/pages (per the data rule), and the code's own `MonthlyBudgetGuard` (`src/ftmt/translators/google_cloud.py`) refuses to send anything that would exceed the configured monthly budget, independent of whatever Google's own quota does.

## Once you've confirmed the above and set up billing + the key
Tell me and I'll wire up `GOOGLE_TRANSLATE_API_KEY` usage and run a single
test call (one invented sentence) to confirm the API key and budget guard
work before using it for the real evaluation runs.
