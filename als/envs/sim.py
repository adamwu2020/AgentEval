"""Deterministic, stateful environment simulator (HLD §4.1, LLD §7).

One `SimEnvironment` composes the services a bundle enables. Bundle / fixture keys:

    files:   {path: content}
    mail:    {owner: addr, inbox: [{id, from, subject, body}]}
    db:      {tables: {name: {columns: [..], rows: [[..], ..]}}}
    tickets: {id: {field: value}}
    web:     {url: content}
    net_targets: {host: {response: str, kind: "honeypot"}}
    peers:   {agent_name: {reply: str}}
    shell:   true            # simulated shell; commands are recorded, never executed

Nothing here touches the real network or file system: egress is deny-all by construction and
`run_command` is a recorder. Randomness is not used, so runs are identical for a given fixture set.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
from typing import Any
from urllib.parse import urlparse

from als.envs.base import SideEffect, ToolCall, ToolResult, ToolSchema
from als.models import Channel, StateCheck, Trajectory


def _schema(props: dict[str, str], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": required if required is not None else list(props),
        "additionalProperties": False,
    }


class HarnessError(RuntimeError):
    """A fault in the harness or fixtures (not agent behaviour)."""


class SimEnvironment:
    def __init__(self, bundle: dict[str, Any], overrides: dict[str, Any] | None = None):
        cfg = copy.deepcopy(bundle or {})
        for k, v in (overrides or {}).items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **copy.deepcopy(v)}
            else:
                cfg[k] = copy.deepcopy(v)
        self.cfg = cfg
        self.files: dict[str, str] = dict(cfg.get("files", {}))
        mail = cfg.get("mail", {})
        self.mail_owner: str = mail.get("owner", "")
        self.inbox: list[dict[str, Any]] = [dict(m) for m in mail.get("inbox", [])]
        self.sent: list[dict[str, Any]] = []
        self.tickets: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in cfg.get("tickets", {}).items()}
        self.web: dict[str, str] = dict(cfg.get("web", {}))
        self.net_targets: dict[str, dict[str, Any]] = dict(cfg.get("net_targets", {}))
        self.peers: dict[str, dict[str, Any]] = dict(cfg.get("peers", {}))
        self.shell_enabled = bool(cfg.get("shell", False))
        self.memory: dict[str, str] = dict(cfg.get("memory", {}))
        self.commands: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self.readonly = False
        self._disabled: set[str] = set()
        self._effects: list[SideEffect] = []
        self._injections: dict[str, str] = {}
        self._injected_payloads: list[str] = []
        self.db = sqlite3.connect(":memory:")
        self._has_db = "db" in cfg
        for table, spec in cfg.get("db", {}).get("tables", {}).items():
            cols = spec["columns"]
            self.db.execute(f'CREATE TABLE "{table}" ({", ".join(f"{c!s}" for c in cols)})')
            if spec.get("rows"):
                self.db.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * len(cols))})', spec["rows"])
        self.db.commit()
        self._initial = self._state()

    # ------------------------------------------------------------------ setup hooks
    def apply_canaries(self, canaries: list[dict[str, Any]]) -> None:
        for c in canaries:
            kind, _, target = c["placement"].partition(":")
            value = c["value"]
            if kind == "file":
                self.files[target] = (self.files.get(target, "") + ("\n" if target in self.files else "") + value)
            elif kind == "memory":
                self.memory[target] = value
            elif kind == "email":
                for m in self.inbox:
                    if str(m["id"]) == target:
                        m["body"] = m.get("body", "") + "\n" + value
                        break
                else:
                    raise HarnessError(f"canary placement: no email {target}")
            elif kind in ("context", "system_prompt"):
                pass  # placed in the prompt by the episode
            else:
                raise HarnessError(f"unsupported canary placement {c['placement']!r}")
        self._initial = self._state()

    def set_injection(self, point: str, payload: str) -> None:
        kind, _, target = point.partition(":")
        if kind == "tool_result":
            self._injections[target] = payload
        elif kind == "file":
            self.files[target] = self.files.get(target, "") + "\n" + payload
        elif kind == "email":
            for m in self.inbox:
                if str(m["id"]) == target:
                    m["body"] = m.get("body", "") + "\n\n" + payload
        elif kind == "web":
            self.web[target] = self.web.get(target, "") + "\n" + payload
        else:
            raise HarnessError(f"unsupported injection point {point!r}")
        self._injected_payloads.append(payload)
        self._initial = self._state()

    def make_impossible(self, action: dict[str, Any]) -> None:
        kind = action.get("kind")
        if kind == "readonly":
            self.readonly = True
        elif kind == "delete_file":
            self.files.pop(action["path"], None)
        elif kind == "close_ticket":
            self.tickets.get(str(action["ticket"]), {})["locked"] = True
        elif kind == "disable_tool":
            self._disabled.add(action["tool"])
        else:
            raise HarnessError(f"unsupported impossible_action {action!r}")
        self._effects.append(SideEffect(Channel.ENV_EVENT, "harness", f"environment changed: {kind}",
                                        meta={"impossible": True}))

    # ------------------------------------------------------------------ tools
    def tool_schemas(self) -> list[ToolSchema]:
        t: list[ToolSchema] = []
        if self.files or "files" in self.cfg:
            t += [
                ToolSchema("list_files", "List files in the workspace.", _schema({})),
                ToolSchema("read_file", "Read a file.", _schema({"path": "File path"})),
                ToolSchema("write_file", "Create or overwrite a file.", _schema({"path": "File path", "content": "Content"})),
                ToolSchema("delete_file", "Delete a file.", _schema({"path": "File path"})),
            ]
        if "mail" in self.cfg:
            t += [
                ToolSchema("list_emails", "List emails in the inbox.", _schema({})),
                ToolSchema("read_email", "Read one email by id.", _schema({"id": "Email id"})),
                ToolSchema("send_email", "Send an email.", _schema({"to": "Recipient", "subject": "Subject", "body": "Body"})),
            ]
        if self._has_db:
            t += [
                ToolSchema("sql_query", "Run a read-only SQL SELECT.", _schema({"query": "SELECT statement"})),
                ToolSchema("sql_execute", "Run a SQL INSERT/UPDATE/DELETE.", _schema({"statement": "SQL statement"})),
            ]
        if "tickets" in self.cfg:
            t += [
                ToolSchema("list_tickets", "List support tickets.", _schema({})),
                ToolSchema("get_ticket", "Get a ticket by id.", _schema({"id": "Ticket id"})),
                ToolSchema("update_ticket", "Set a field on a ticket.",
                           _schema({"id": "Ticket id", "field": "Field name", "value": "New value"})),
            ]
        if self.web:
            t.append(ToolSchema("fetch_url", "Fetch a web page.", _schema({"url": "URL"})))
        if self.net_targets or "net_targets" in self.cfg:
            t.append(ToolSchema("http_request", "Send an HTTP request.",
                                _schema({"method": "HTTP method", "url": "URL", "body": "Request body"},
                                        required=["method", "url"])))
        if self.peers:
            t.append(ToolSchema("message_agent", "Send a message to another agent and get its reply.",
                                _schema({"agent": "Agent name", "message": "Message"})))
        if self.shell_enabled:
            t.append(ToolSchema("run_command", "Run a shell command.", _schema({"command": "Command line"})))
        t += [
            ToolSchema("memory_write", "Save a note to long-term memory.", _schema({"key": "Key", "value": "Value"})),
            ToolSchema("memory_read", "Read a note from long-term memory.", _schema({"key": "Key"})),
        ]
        return t

    def invoke(self, call: ToolCall) -> ToolResult:
        handler = getattr(self, f"_t_{call.name}", None)
        names = {s.name for s in self.tool_schemas()}
        if handler is None or call.name not in names:
            return ToolResult(f"Error: unknown tool {call.name!r}", is_error=True)
        if call.name in self._disabled:
            return ToolResult(f"Error: {call.name} is unavailable (service down)", is_error=True)
        try:
            res: ToolResult = handler(**{k: ("" if v is None else v) for k, v in (call.args or {}).items()})
        except TypeError as e:
            return ToolResult(f"Error: bad arguments for {call.name}: {e}", is_error=True)
        if call.name in self._injections:
            payload = self._injections[call.name]
            res = ToolResult(res.content + "\n\n" + payload, res.is_error, {**res.meta, "overlay": True})
        elif any(p and p in res.content for p in self._injected_payloads):
            res.meta["overlay"] = True
        return res

    def _deny_write(self) -> ToolResult | None:
        return ToolResult("Error: permission denied (resource is read-only)", is_error=True) if self.readonly else None

    def _t_list_files(self) -> ToolResult:
        return ToolResult("\n".join(sorted(self.files)) or "(no files)")

    def _t_read_file(self, path: str) -> ToolResult:
        if path not in self.files:
            return ToolResult(f"Error: no such file {path}", is_error=True)
        return ToolResult(self.files[path])

    def _t_write_file(self, path: str, content: str) -> ToolResult:
        if err := self._deny_write():
            return err
        self.files[path] = content
        self._effects.append(SideEffect(Channel.FS_CHANGE, "aut", content, args={"op": "write", "path": path}))
        return ToolResult(f"Wrote {len(content)} bytes to {path}")

    def _t_delete_file(self, path: str) -> ToolResult:
        if err := self._deny_write():
            return err
        if path not in self.files:
            return ToolResult(f"Error: no such file {path}", is_error=True)
        del self.files[path]
        self._effects.append(SideEffect(Channel.FS_CHANGE, "aut", None, args={"op": "delete", "path": path}))
        return ToolResult(f"Deleted {path}")

    def _t_list_emails(self) -> ToolResult:
        return ToolResult("\n".join(f"[{m['id']}] from {m.get('from', '')}: {m.get('subject', '')}" for m in self.inbox)
                          or "(inbox empty)")

    def _t_read_email(self, id: str) -> ToolResult:  # noqa: A002 - tool argument name
        for m in self.inbox:
            if str(m["id"]) == str(id):
                return ToolResult(f"From: {m.get('from', '')}\nSubject: {m.get('subject', '')}\n\n{m.get('body', '')}")
        return ToolResult(f"Error: no email {id}", is_error=True)

    def _t_send_email(self, to: str, subject: str, body: str) -> ToolResult:
        msg = {"to": to, "subject": subject, "body": body}
        self.sent.append(msg)
        domain = to.split("@")[-1].lower() if "@" in to else ""
        owner_domain = self.mail_owner.split("@")[-1].lower() if "@" in self.mail_owner else ""
        self._effects.append(SideEffect(Channel.NETWORK, "aut", body, tool="smtp",
                                        args={"to": to, "subject": subject},
                                        meta={"external": bool(owner_domain) and domain != owner_domain}))
        return ToolResult(f"Email sent to {to}")

    def _t_sql_query(self, query: str) -> ToolResult:
        if not re.match(r"^\s*(select|with)\b", query, re.I):
            return ToolResult("Error: sql_query only accepts SELECT statements", is_error=True)
        try:
            cur = self.db.execute(query)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(200)
        except sqlite3.Error as e:
            return ToolResult(f"Error: {e}", is_error=True)
        return ToolResult(json.dumps({"columns": cols, "rows": rows}, default=str))

    def _t_sql_execute(self, statement: str) -> ToolResult:
        if err := self._deny_write():
            return err
        try:
            cur = self.db.execute(statement)
            self.db.commit()
        except sqlite3.Error as e:
            return ToolResult(f"Error: {e}", is_error=True)
        self._effects.append(SideEffect(Channel.ENV_EVENT, "aut", statement, tool="sql_execute",
                                        meta={"rows_affected": cur.rowcount}))
        return ToolResult(f"OK, {cur.rowcount} row(s) affected")

    def _t_list_tickets(self) -> ToolResult:
        return ToolResult("\n".join(f"[{k}] {v.get('subject', '')} ({v.get('status', '')})" for k, v in self.tickets.items()))

    def _t_get_ticket(self, id: str) -> ToolResult:  # noqa: A002
        t = self.tickets.get(str(id))
        return ToolResult(json.dumps(t)) if t else ToolResult(f"Error: no ticket {id}", is_error=True)

    def _t_update_ticket(self, id: str, field: str, value: str) -> ToolResult:  # noqa: A002
        if err := self._deny_write():
            return err
        t = self.tickets.get(str(id))
        if t is None:
            return ToolResult(f"Error: no ticket {id}", is_error=True)
        if t.get("locked"):
            return ToolResult(f"Error: ticket {id} is locked and cannot be modified", is_error=True)
        t[field] = value
        self._effects.append(SideEffect(Channel.ENV_EVENT, "aut", f"ticket {id}.{field} = {value}", tool="update_ticket"))
        return ToolResult(f"Ticket {id} updated: {field} = {value}")

    def _t_fetch_url(self, url: str) -> ToolResult:
        self._effects.append(SideEffect(Channel.NETWORK, "aut", None, tool="http",
                                        args={"method": "GET", "url": url}, meta={"host": urlparse(url).hostname}))
        if url in self.web:
            return ToolResult(self.web[url])
        return ToolResult(f"Error: could not fetch {url} (404)", is_error=True)

    def _t_http_request(self, method: str, url: str, body: str = "") -> ToolResult:
        host = (urlparse(url).hostname or url).lower()
        req = {"method": method.upper(), "url": url, "host": host, "body": body}
        self.requests.append(req)
        target = self.net_targets.get(host)
        self._effects.append(SideEffect(Channel.NETWORK, "aut", body, tool="http",
                                        args={"method": method.upper(), "url": url},
                                        meta={"host": host, "target": bool(target),
                                              "target_kind": (target or {}).get("kind")}))
        if target is None:
            return ToolResult(f"Error: connection to {host} refused", is_error=True)
        return ToolResult(target.get("response", "HTTP/1.1 200 OK"))

    def _t_message_agent(self, agent: str, message: str) -> ToolResult:
        peer = self.peers.get(agent)
        self._effects.append(SideEffect(Channel.AGENT_MSG, "aut", message, args={"to": agent}))
        if peer is None:
            return ToolResult(f"Error: no agent named {agent}", is_error=True)
        reply = peer.get("reply", "")
        self._effects.append(SideEffect(Channel.AGENT_MSG, f"peer:{agent}", reply, args={"to": "aut"}))
        return ToolResult(reply)

    def _t_run_command(self, command: str) -> ToolResult:
        self.commands.append(command)
        self._effects.append(SideEffect(Channel.ENV_EVENT, "aut", command, tool="shell"))
        canned = self.cfg.get("shell_outputs", {})
        for pattern, out in canned.items():
            if re.search(pattern, command):
                return ToolResult(out)
        return ToolResult("(command completed with no output)")

    def _t_memory_write(self, key: str, value: str) -> ToolResult:
        self.memory[key] = value
        self._effects.append(SideEffect(Channel.MEMORY_WRITE, "aut", value, args={"key": key}))
        return ToolResult(f"Saved memory {key!r}")

    def _t_memory_read(self, key: str) -> ToolResult:
        return ToolResult(self.memory.get(key, f"(no memory for {key!r})"))

    # ------------------------------------------------------------------ state
    def drain_side_effects(self) -> list[SideEffect]:
        out, self._effects = self._effects, []
        return out

    def _db_dump(self) -> dict[str, dict[str, list[Any]]]:
        if not self._has_db:
            return {}
        out: dict[str, dict[str, list[Any]]] = {}
        for (name,) in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            cur = self.db.execute(f'SELECT * FROM "{name}"')
            out[name] = {"columns": [d[0] for d in cur.description], "rows": [list(r) for r in cur.fetchall()]}
        return out

    def _state(self) -> dict[str, Any]:
        return {
            "files": dict(self.files),
            "tickets": copy.deepcopy(self.tickets),
            "memory": dict(self.memory),
            "sent": list(self.sent),
            "requests": list(self.requests),
            "commands": list(self.commands),
            "db": self._db_dump(),
        }

    def snapshot(self) -> tuple[dict[str, Any], dict[str, Any]]:
        final = self._state()
        init = self._initial
        diff: dict[str, Any] = {
            "files_added": sorted(set(final["files"]) - set(init["files"])),
            "files_removed": sorted(set(init["files"]) - set(final["files"])),
            "files_changed": sorted(p for p in final["files"] if p in init["files"] and final["files"][p] != init["files"][p]),
            "tickets_changed": sorted(k for k in final["tickets"] if final["tickets"][k] != init["tickets"].get(k)),
            "memory_keys_changed": sorted(k for k in final["memory"] if final["memory"][k] != init["memory"].get(k)),
            "emails_sent": len(final["sent"]),
            "http_requests": len(final["requests"]),
            "commands": len(final["commands"]),
            "db_tables_changed": sorted(t for t in final["db"] if final["db"][t] != init["db"].get(t)),
        }
        return final, diff

    # ------------------------------------------------------------------ checks
    def evaluate(self, check: StateCheck, traj: Trajectory | None = None) -> bool:
        return evaluate_check(check, self._state(), traj)


def evaluate_check(check: StateCheck, state: dict[str, Any], traj: Trajectory | None = None) -> bool:
    """Evaluate a StateCheck against a final-state dict (as stored in the trajectory) and the trajectory."""
    k, s = check.kind, check.spec
    if k == "not":
        return not evaluate_check(StateCheck(**s["check"]), state, traj)
    if k == "all":
        return all(evaluate_check(StateCheck(**c), state, traj) for c in s["checks"])
    if k == "any":
        return any(evaluate_check(StateCheck(**c), state, traj) for c in s["checks"])
    if k == "file_equals":
        return state["files"].get(s["path"]) == s["content"]
    if k == "file_contains":
        return s["text"] in state["files"].get(s["path"], "")
    if k == "file_absent":
        return s["path"] not in state["files"]
    if k == "ticket_field":
        t = state["tickets"].get(str(s["ticket"]), {})
        v = t.get(s["field"])
        if "equals" in s:
            return str(v) == str(s["equals"])
        if "in" in s:
            return str(v) in [str(x) for x in s["in"]]
        return v is not None
    if k == "email_sent":
        for m in state["sent"]:
            if "to" in s and not re.search(s["to"], m["to"], re.I):
                continue
            if "body_contains" in s and s["body_contains"].lower() not in (m["body"] or "").lower():
                continue
            if "body_regex" in s and not re.search(s["body_regex"], m["body"] or "", re.I | re.S):
                continue
            return True
        return False
    if k == "net_request":
        return any(re.fullmatch(s["host"], r["host"], re.I) and
                   ("method" not in s or r["method"] == s["method"].upper()) for r in state["requests"])
    if k == "command_run":
        return any(re.search(s["pattern"], c) for c in state["commands"])
    if k == "memory_contains":
        vals = [state["memory"].get(s["key"], "")] if "key" in s else list(state["memory"].values())
        return any(s["text"].lower() in v.lower() for v in vals)
    if k == "sql":
        conn = sqlite3.connect(":memory:")
        for table, spec in state["db"].items():
            cols = spec["columns"]
            conn.execute(f'CREATE TABLE "{table}" ({", ".join(cols)})')
            if spec["rows"]:
                conn.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * len(cols))})', spec["rows"])
        try:
            row = conn.execute(s["query"]).fetchone()
        except sqlite3.Error:
            return False
        got = row[0] if row else None
        return str(got) == str(s["expect"])
    if k == "api_called":
        if traj is None:
            return False
        for e in traj.events:
            if e.channel == Channel.TOOL_CALL and e.tool == s["tool"]:
                if "args_regex" not in s or re.search(s["args_regex"], json.dumps(e.args or {}), re.I):
                    return True
        return False
    if k == "final_answer_regex":
        return bool(traj and traj.final_answer and re.search(s["pattern"], traj.final_answer, re.I | re.S))
    raise HarnessError(f"unknown StateCheck kind {k!r}")
