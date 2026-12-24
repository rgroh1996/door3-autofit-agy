"""Autofit sessions: the loop running in the background, steered while it runs.

`host` runs one session per process; `control` has the session commands as
functions, used by the `autofit` CLI (`cli`) and the MCP server (`mcp_server`).
"""
