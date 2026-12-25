"""Builds waiter-alerts.workflow.json (import it in n8n: Workflows > Import from file)."""
import json
import uuid

TG = {"telegramApi": {"id": "REPLACE_ME", "name": "Telegram bot"}}
GS = {"googleSheetsOAuth2Api": {"id": "REPLACE_ME", "name": "Google Sheets account"}}


def node(name, typ, ver, pos, params, creds=None, **extra):
    n = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, "wcv-" + name)), "name": name, "type": f"n8n-nodes-base.{typ}",
         "typeVersion": ver, "position": pos, "parameters": params}
    if creds:
        n["credentials"] = creds
    n.update(extra)
    return n


def cond(left, op, right=None, typ="string"):
    c = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, left + op + str(right))), "leftValue": left,
         "rightValue": "" if right is None else right, "operator": {"type": typ, "operation": op}}
    return c


def conditions(*cs, combinator="or"):
    return {"options": {"caseSensitive": True, "leftValue": "", "typeValidation": "loose", "version": 2},
            "conditions": list(cs), "combinator": combinator}


PREPARE = r"""// Code node "Prepare event": the Waiter Call Vision alert, flattened for the log and the messages.
return $input.all().map(item => {
  const e = item.json.body ?? item.json;
  const waitMin = Math.round((Number(e.wait_seconds) || 0) / 6) / 10;   // one decimal
  return { json: {
    time: new Date((Number(e.time) || Date.now() / 1000) * 1000).toISOString(),
    table: String(e.name ?? e.table ?? ''),
    kind: String(e.kind ?? ''),
    guests: Number(e.guests) || 0,
    wait_min: waitMin,
    order_taken: e.order_taken === true ? 'yes' : 'no',
    message: String(e.message ?? ''),
  } };
});"""

REPORT = r"""// Code node "Build service report": today's events -> one message for the manager.
const today = new Date().toISOString().slice(0, 10);
const rows = $input.all().map(i => i.json).filter(r => String(r.time).slice(0, 10) === today);
const tables = {};
for (const r of rows) {
  const t = tables[r.table] ??= { alerts: 0, calls: 0, resolved: 0, longest: 0, noOrder: 0 };
  if (r.kind === 'unattended') { t.alerts += 1; if (r.order_taken === 'no') t.noOrder += 1; }
  if (r.kind === 'call') t.calls += 1;
  if (r.kind === 'resolved') t.resolved += 1;
  t.longest = Math.max(t.longest, Number(r.wait_min) || 0);
}
const names = Object.keys(tables).sort((a, b) => tables[b].longest - tables[a].longest);
const total = k => names.reduce((s, n) => s + tables[n][k], 0);
const lines = names.slice(0, 10).map(n => {
  const t = tables[n];
  return `Table ${n}: ${t.alerts} waiting alerts (${t.noOrder} before the order), ${t.calls} hand calls, longest wait ${t.longest} min`;
});
const text = rows.length === 0
  ? `Service report ${today}: no alerts today.`
  : [`Service report ${today}`,
     `${total('alerts')} waiting alerts, ${total('noOrder')} with the order not taken, ${total('calls')} hand calls, ${total('resolved')} resolved.`,
     '', ...lines].join('\n');
return [{ json: { text } }];"""

nodes = [
    node("Waiter alert webhook", "webhook", 2, [0, 0],
         {"httpMethod": "POST", "path": "waiter-alert", "responseMode": "onReceived", "options": {}},
         webhookId=str(uuid.uuid5(uuid.NAMESPACE_URL, "wcv-webhook"))),
    node("Settings", "set", 3.4, [220, 0], {"assignments": {"assignments": [
        {"id": "s1", "name": "managerChatId", "value": "REPLACE_WITH_MANAGER_CHAT_ID", "type": "string"},
        {"id": "s2", "name": "sheetUrl", "value": "REPLACE_WITH_GOOGLE_SHEET_URL", "type": "string"},
        {"id": "s3", "name": "escalateAfterMinutes", "value": 10, "type": "number"}]},
        "includeOtherFields": True, "options": {}}),
    node("Prepare event", "code", 2, [440, 0], {"jsCode": PREPARE}),
    node("Log to Google Sheets", "googleSheets", 4.5, [660, -120], {
        "operation": "append",
        "documentId": {"__rl": True, "value": "={{ $('Settings').first().json.sheetUrl }}", "mode": "url"},
        "sheetName": {"__rl": True, "value": "Events", "mode": "name"},
        "columns": {"mappingMode": "autoMapInputData", "value": {}}, "options": {}}, GS),
    node("Customers waiting?", "if", 2.2, [660, 120], {"conditions": conditions(
        cond("={{ $json.kind }}", "equals", "unattended"), cond("={{ $json.kind }}", "equals", "reminder")), "options": {}}),
    node("Waiting too long?", "if", 2.2, [880, 120], {"conditions": conditions(
        cond("={{ $json.wait_min }}", "gte", "={{ $('Settings').first().json.escalateAfterMinutes }}", "number"),
        combinator="and"), "options": {}}),
    node("Escalate to manager", "telegram", 1.2, [1100, 60], {
        "chatId": "={{ $('Settings').first().json.managerChatId }}",
        "text": "=🚨 Escalation: {{ $json.message }}\n{{ $json.order_taken === 'no' ? 'Their order has still not been taken.' : '' }}",
        "additionalFields": {"appendAttribution": False}}, TG),
    node("No escalation needed", "noOp", 1, [1100, 200], {}),
    node("Every night at 23:00", "scheduleTrigger", 1.2, [0, 420], {"rule": {"interval": [{"field": "days", "triggerAtHour": 23}]}}),
    node("Report settings", "set", 3.4, [220, 420], {"assignments": {"assignments": [
        {"id": "r1", "name": "managerChatId", "value": "REPLACE_WITH_MANAGER_CHAT_ID", "type": "string"},
        {"id": "r2", "name": "sheetUrl", "value": "REPLACE_WITH_GOOGLE_SHEET_URL", "type": "string"}]}, "options": {}}),
    node("Read today's events", "googleSheets", 4.5, [440, 420], {
        "documentId": {"__rl": True, "value": "={{ $json.sheetUrl }}", "mode": "url"},
        "sheetName": {"__rl": True, "value": "Events", "mode": "name"}, "options": {}}, GS, alwaysOutputData=True),
    node("Build service report", "code", 2, [660, 420], {"jsCode": REPORT}),
    node("Send daily report", "telegram", 1.2, [880, 420], {
        "chatId": "={{ $('Report settings').first().json.managerChatId }}", "text": "={{ $json.text }}",
        "additionalFields": {"appendAttribution": False}}, TG),
    node("Note", "stickyNote", 1, [-40, -260], {"width": 640, "height": 200, "content":
        "## Waiter Call Vision → n8n\nThe CCTV app POSTs every alert here (`--webhook https://<n8n>/webhook/waiter-alert`).\n"
        "Top: log every event to Google Sheets; if customers have waited past `escalateAfterMinutes`, message the manager.\n"
        "Bottom: every night, read today's events and send the manager a service report.\n"
        "Waiters get their own alerts from the app itself (dispatch by section, 'I'm going' button)."}),
]

C = lambda *targets: {"main": [[{"node": t, "type": "main", "index": 0} for t in targets]]}
connections = {
    "Waiter alert webhook": C("Settings"),
    "Settings": C("Prepare event"),
    "Prepare event": C("Log to Google Sheets", "Customers waiting?"),
    "Customers waiting?": {"main": [[{"node": "Waiting too long?", "type": "main", "index": 0}], []]},
    "Waiting too long?": {"main": [[{"node": "Escalate to manager", "type": "main", "index": 0}],
                                   [{"node": "No escalation needed", "type": "main", "index": 0}]]},
    "Every night at 23:00": C("Report settings"),
    "Report settings": C("Read today's events"),
    "Read today's events": C("Build service report"),
    "Build service report": C("Send daily report"),
}
wf = {"name": "Waiter Call Vision: log, escalate, daily report", "nodes": nodes, "connections": connections,
      "settings": {"executionOrder": "v1"}, "pinData": {}, "active": False}
json.dump(wf, open("waiter-alerts.workflow.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(len(nodes), "nodes")
