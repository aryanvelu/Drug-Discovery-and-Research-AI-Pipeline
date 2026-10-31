# .claude

These files help build the project. They are not the app, and the app never uses them.

- `agents/`: instructions for each helper role: builder, test writer, debugger, code reviewer and model experimenter.
- `hooks/`: `guard.py` blocks helpers from writing outside their allowed folders or running destructive commands.
- `skills/`: step-by-step routines for proposing a design and for finishing a piece of work.
- `settings.json`: makes each helper's separate working copy start from the current local commit.
