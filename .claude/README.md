# .claude

These files help build the project. They are not the app, and the app never uses them.

- `agents/`: instructions for each helper role: builder, test writer, debugger, code reviewer and model experimenter.
- `hooks/`: `guard.py` blocks helpers from writing outside their allowed folders or running destructive commands.
- `skills/`: short playbooks Claude loads when the matching situation comes up — the project's rules and the traps it has already hit. See `skills/README.md`.
- `settings.json`: makes each helper's separate working copy start from the current local commit.
