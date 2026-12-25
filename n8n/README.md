# n8n workflow for Waiter Call Vision

`waiter-alerts.workflow.json` (14 nodes, 2 triggers; built by `build_workflow.py`):

1. **Every alert** the CCTV app POSTs to `/webhook/waiter-alert` → cleaned up (Code) → appended to a Google Sheet (*Events* tab) → if customers have waited 10 minutes or more, the manager gets a Telegram escalation ("order still not taken" when true).
2. **Every night at 23:00** → today's rows are read back → per-table report (waiting alerts, alerts before the order, hand calls, resolved, longest wait) → Telegram message to the manager.

Waiters get their own alerts from the app (dispatch by section, "I'm going" button); n8n adds the log, the manager escalation and the report.

## Set up
1. n8n → *Workflows → Import from file* → `waiter-alerts.workflow.json`.
2. Add a **Telegram** credential (bot token from @BotFather) and a **Google Sheets** credential.
3. Fill in the **Settings** and **Report settings** nodes: manager chat id, Google Sheet URL, escalation minutes.
4. Make a Google Sheet with an *Events* tab (headers: time, table, kind, guests, wait_min, order_taken, message).
5. Activate it and start the app with `--webhook https://<your-n8n>/webhook/waiter-alert`.

Both code nodes were run on sample alerts; the workflow has not yet been run inside n8n.
