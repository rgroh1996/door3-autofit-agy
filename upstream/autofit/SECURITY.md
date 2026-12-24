# Security

Please do not report security problems in a public issue.

Report them privately through GitHub:
[Report a vulnerability](https://github.com/PriorLabs/autofit/security/advisories/new).
Say what an attacker can do, how to reproduce it, and which version or commit you
tested. We will reply in the advisory.

## What counts

Autofit's agent writes and runs code on your machine with your environment (see
"What runs on your machine" in the plugin's
[README](plugins/autofit/README.md)). That it does so is by design. Reports we
want include:

- a way for data or another session to make Autofit run code or read files
  beyond what the README describes
- the TabPFN token or other secrets leaking: into logs, the feedback zip, other
  users on the same machine, or the network
- the plugin's hooks or install scripts writing outside `~/.autofit` and Claude
  Code's plugin folders

Problems in Claude Code itself or in the TabPFN API go to Anthropic and Prior Labs
through separate channels.
