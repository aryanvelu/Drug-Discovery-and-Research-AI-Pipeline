"""Tests for bioagents.pathways, agent 13: the Reactome client (7.1) and the STRING client (7.2).

Written against docs/CONTRACT.md 18.0, 18.1, 18.2 and the 18.17 amendments. Two rules carry most of the
weight here and both are attacked from both sides:

* **absence is not failure, and failure is not absence** (Reactome answers "no pathway for this protein"
  with an HTTP 404 that carries its own `NOT_FOUND` body; a wrong path or a 500 must still raise);
* **a STRING combined score never travels without its seven channel scores**, and an edge carried by text
  mining says so.

No test touches the network: every request goes through `httpx.MockTransport` and a socket guard makes a
real connection fail loudly.
"""
