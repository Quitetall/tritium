# Writing a reference page

From the project root, run `just man-new optimizer my-method`. Edit the
new file in `docs/reference/`, then run `just man-check` with Python 3.11+
and just. Start with [SGD](reference/sgd.md) for a short example.

To read the manual locally, install Pandoc and run these commands in a
fresh output directory outside the checkout.

```sh
just man-build /tmp/tritium-manual/man
man -l /tmp/tritium-manual/man/man3/tritium-eat.3
man -l /tmp/tritium-manual/man/man7/tritium-salt.7
```

| Topic | What it covers |
|---|---|
| [EAT-O](reference/eat.md) | Ternary residual updates, device state and checkpoint recovery |
| [SGD](reference/sgd.md) | Training without per-weight optimizer state |
| [AdamW](reference/adamw.md) | Adaptive steps and decoupled weight decay |
| [Muon](reference/muon.md) | Momentum updates for matrices |
| [SALT](reference/salt.md) | Quantization budgets, plane storage and execution layouts |

## The reference/1 convention

One topic is one UTF-8 Markdown file. The filename stem is its unique name.
Use lowercase letters, digits and single hyphens. A TOML header between
lines containing `+++` supplies two required fields, `category` and a
one-line `summary`. Optionally add `status` and a `see_also` array of
other topic names. The renderer derives NAME, manual section numbers
and SEE ALSO links. Keep generated files out of the repository.

Use unindented `##` headings in [profile order](reference/profile.toml).
Give a minimal invocation under Synopsis, explain when to use it under
Description and show a concrete task under Examples. Use triple backticks
for code. Skip irrelevant sections. For a new category or optional heading,
edit the profile once. The checker validates layout and links. Neither
checking nor rendering executes code from a page.

To reuse this profile, copy the TOML file, change the project name, prefix
and category mapping, then point `scripts/reference.py --root DIR` at the
new collection. Use `--out DIR` to generate manual pages. The renderer
uses Pandoc. This convention borrows OpenWarrant's TOML and Markdown style.
It defines no work-item lifecycle and requires no Liminal plugin.
