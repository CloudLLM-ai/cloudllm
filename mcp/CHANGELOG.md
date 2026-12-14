# Changelog

## 0.4.3 (2026-12-13)

- `tools/list` now advertises only tools routed to their owning protocol.
  If you registered a remote client under an alias, register each tool by name.
- Clients share concurrent discovery requests and respect a zero cache TTL.
  Response decoding failures emit `ToolError`.
- Builds without the `server` feature support custom adapters. Starting a server
  without an adapter returns an error. Server streaming dependencies are optional.
