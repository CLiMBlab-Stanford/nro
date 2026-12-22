# Contrasts registration

`nro contrasts` lists, inspects, validates, registers, and compiles the YAML
contrasts definitions in the selected definitions store. It does not open the
registry, request fits, or change source BIDS data. To create a definition from
events or to make a reviewed change to an existing one, use the commands in
[create and edit](authoring.md).

```bash
nro contrasts list
nro contrasts show langlocSN/main
nro contrasts validate langlocSN /path/to/model.yml
nro contrasts register langlocSN/alternative /path/to/model.yml
nro contrasts compile langlocSN/main --config main
```

| Subcommand | Behavior |
| --- | --- |
| `list` | Print each `ANALYSIS/VARIANT` ID with its set memberships. `-` means the definition belongs to no set. |
| `show ID` | Print the validated YAML of one definition. |
| `validate ANALYSIS FILE` | Check that the file uses supported contrasts syntax. Nothing is written and no dataset is inspected. |
| `register ANALYSIS/VARIANT FILE` | Validate the file and publish it as `contrasts/ANALYSIS/VARIANT.yml` in one store transaction, as `nro def apply` does. Registering an existing ID is an error. |
| `compile ID [--config CONFIG]` | Print the Stats Models template combined with a contrasts configuration, `main` by default. |

Each part of a contrasts ID may contain letters, digits, and hyphens. A
single-task definition uses `ANALYSIS` as its source task. A multi-task definition
declares a nonempty `tasks` list.

The template that `compile` prints includes session and subject summaries. It
shows the definition before any data are attached. During execution, nro omits the
session nodes for data without sessions and saves run-specific documents with
the observed nuisance columns and the resolved event HRFs. Whether each
variable is available and each contrast is estimable is checked only when the
data are present.

Registering a definition requires write permission on the definitions store. On a
shared installation, coordinate definition changes with its maintainers.
Registration alone requests no work. Select definitions in `nro run` with
`--analysis`, `--task`, `--contrasts`, or `--contrasts-set`. Contrasts requests default
to set `main`. See [contrasts definitions](../contrasts-definitions.md) for syntax and
membership rules, and [contrasts](../modules/contrasts.md) for processing and
output layout.

`python -m nro.bin.contrasts` exposes the same parser. `nro models` is a
deprecated alias for `nro contrasts`.
