# EngineTailor

Read [AGENTS.md](AGENTS.md) for roles, branch rules and acceptance requirements,
then [the design principles](docs/PHILOSOPHY.md). In a generated `base` checkout,
start with [the substrate guide](docs/SUBSTRATE.md). A CPU rehearsal does not
qualify a target.

On `main`, look for target definitions in `targets/`, not `tasks/`. To resume a
campaign, run `python -m enginetailor campaign status --name <name>` and check
`git worktree list`. A branch name alone cannot tell you whether a task passed
verification. Follow the [campaign workflow](orchestrate/campaign/README.md)
before dispatching or integrating work.
