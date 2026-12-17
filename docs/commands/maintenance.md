# Installation, cleanup, and publication

This page covers the commands that maintain an installation and its data. It
starts with setup, site settings, and `nro doctor`. It then describes the three
cleanup commands, `purge`, `gc`, and `freshen`, followed by the project-level
operations `project rename` and `migrate`, and finally `publish`.

## `./install` and `nro setup`

`./install` and `nro setup` run the same installer. The first setup of a
checkout declares its role with `--mode personal`, `--mode shared`, or
`--mode branch`, or the one-letter forms `p`, `s`, and `b`. The interactive
prompt accepts the same values. A new checkout uses branch mode automatically
when your dispatcher already has a default installation. Running setup in an
existing shared checkout connects your launcher to it, unless you pass
`--maintain`. The [installation guide](../installation.md) describes the
effects of each mode and the permissions it needs.

| Option | Meaning |
| --- | --- |
| `--mode personal/shared/branch` | Declare the role of the first installation. Branch mode reuses an existing site read-only. |
| `--maintain` | Allow maintenance of the shared environment and resources. |
| `--drain [wait/stop]` | Skip the live upgrade and quiet the shared worker pool without prompting. `wait`, the default, lets running work finish; `stop` stops it now. Demand is preserved. |
| `--site PATH` | Choose the location of the generated definitions-locator file during first setup. |
| `--default-parent-dir PATH` | Choose the parent directory for the storage and resource paths proposed during first setup. |
| `--bin-dir PATH` | Put your launcher in this directory. |
| `--default` | Make this checkout your default outside registered checkouts. |
| `--replace-launcher` | Back up and replace a recognized older fixed-path launcher. |
| `--convert-to-branch` | Convert a quiescent shared checkout to branch mode, keeping its environment. |
| `--non-interactive` | Use the supplied settings without prompting. |
| `--offline` | Forbid new resource downloads. Dependencies must already be cached or installed. |
| `--without-oslom` | Omit OSLOM and its Python dependencies for this invocation. |
| `--without-marss` | Omit the official MARSS package and its Python dependencies. |
| `--without-viewer` | Omit Connectome Workbench support for scene viewing and rendering. |
| `--with-bidsify` | Include the Flywheel, dcm2bids, DICOM, and Google Drive dependencies. |
| `--with-cicada` | Include the pinned pycicada classification backend. |
| `--with-lesion` | Include the lesion-masking dependencies. |
| `--dev` | Include the locked test dependencies. |
| `--accept-qunex-license` | Accept the QuNex terms so images can be acquired unattended. |
| `--local` | Do not require Slurm. |

Ctrl-C exits with status 130 and prints one cancellation message. To resume an
incomplete shared setup, run `./install --maintain`. Accepting the defaults
does not remove the need for license files and suitable host permissions.

## `nro site`

`nro site` reads and changes site settings:

* `ls [PREFIX]` lists settings with their effective values and lifecycles.
* `get [KEY ...]` prints selected values.
* `set KEY=VALUE ...` validates the updates and saves them atomically in the
  protected definitions document.
* `edit` opens the interactive editor.
* `validate` checks the current document.

On a shared site, changes to storage and installation resources require
`--maintain`. Changes to live execution limits are passed to a running
scheduler automatically, as described under
[site execution policy](work.md#site-execution-policy). No site operation
starts a scheduler only to apply a setting.

`nro paths`, `nro get`, and `nro set` remain as compatibility aliases.

## `nro doctor`

`nro doctor` reports the checkout, branch, environment, executable, and site
settings that this invocation selects, and checks that they work. By default it
checks Python packages, configured resources, filesystem access, and the Slurm
executables. `--deep` also imports the scientific libraries, validates all
definitions, starts containers, and checks tool availability, template
checksums, and image receipts.

`--local` makes Slurm optional and `--without-oslom` makes OSLOM optional.
`--json` prints structured results. The command exits nonzero when a required
check fails. It does not install resources or process subject data.

## `nro purge`

`nro purge` deletes owned public derivatives, private intermediates, and their
logs. Selectors narrow the scope, and an omitted selector matches everything.
nro tells its own outputs apart from unrelated derivatives by ownership
receipts and module contracts.

```bash
nro purge -P nptl -p t20 -m clean --dry-run
nro purge -P nptl -p t20 -m clean
```

The command shows a pageable list of the public and private paths it will
remove and asks for confirmation. `-f`/`--force` skips the confirmation, and
`--dry-run` reports without deleting. `-l`/`--logs` removes only matching
attempt logs and logs of inactive workers. `--json` prints a structured result,
and `--work-root` overrides the root for private files. The selected work items
must have no active attempts.

Deletion is permanent. Files are not moved to a trash directory. A bare
`nro purge` selects every controlled derivative owned by the current branch in
every project, including historical lineages. Inherited outputs are excluded.
`--force` only skips the prompt. It does not make it safe to delete work that
another user needs. After removing files, purge removes empty parent
directories within the controlled derivative, WORK, control, and log trees, and
keeps the roots of those trees.

### Effects on other work

Purge withdraws existing demand for the selected work and for the targets that
depend on it. Unrelated targets from the same request stay active.

Deleting an upstream artifact also invalidates its consumers and requests
cancellation of their active attempts, even when those consumers were not
selected. Their files are not deleted. Purge reserves the selected outputs and
waits up to 30 seconds for the consumers to confirm shutdown, without holding
the registry lock while it waits. If shutdown is not confirmed, purge deletes
nothing, and you can retry after the attempts stop. The invalidation and
cancellation stay in effect. `--dry-run` neither invalidates nor cancels work.

After a successful deletion, the scheduler removes purged work-item records
that no surviving registered artifact refers to. A purged upstream record stays
when a surviving downstream artifact needs it to describe its DAG. Purging that
downstream artifact later makes the ancestor record eligible for removal.

### Interrupted purges

Repeat an interrupted purge to recover its mutation lock and reservation. The
scheduler keeps an approved purge and finishes it before later requests, even
if the invoking terminal disconnects. Large purges report validation and
deletion progress on stderr. Registry repair refuses to run while a mutation
reservation is unresolved, so that it cannot discard the barrier while files
might still be changing.

### Removing work that uses excluded inputs

After you exclude source paths in markup, run purge with `--excluded`:

```bash
nro purge --excluded --dry-run
nro purge --excluded
```

This mode finds owned work items whose recorded raw inputs are now excluded by
their current markup. It follows the registered DAG to every downstream
consumer, purges that whole closure, and withdraws its demand. A clean run or a
subject-level aggregate therefore cannot keep a derivative that was built from
an excluded run. Other selectors narrow the affected roots, but downstream
consumers are included even when they fall outside a module or entity
selector. Work configured with `markup: null` is unaffected. `--excluded`
cannot be combined with `--logs` or `--cache`, and it still refuses work with
active attempts.

### Removing only intermediates

`--work-only` removes private `WORK` intermediates from the selected work items
and leaves their public derivatives, scheduler records, artifact states, and
logs in place:

```bash
nro purge -P climb -m func --work-only --dry-run
nro purge -P climb -m func --work-only
```

It removes each selected work item's whole `WORK` directory, including files
that no step declares. Removed intermediates do not make the work items stale.
If a later run must rebuild a product, it regenerates the intermediates that
product needs. This mode refuses work with active attempts and cannot be
combined with `--logs` or `--cache`.

`--retention-level LEVEL` keeps the intermediates that `LEVEL` keeps. `LEVEL`
is a non-negative integer or `all`. Level 0 keeps no intermediates, each higher
level keeps more, and `all` keeps every intermediate, so
`--work-only --retention-level all` removes nothing. The levels are listed in
[Retention levels](work.md#retention-levels). They are not part of any
scientific contract, so adding levels changes what a number keeps but never
makes an artifact stale.

Between 0 and `all`, a WORK-only purge removes only the step directories that
the level drops, and only for the functional module, which keeps one directory
per step. Other modules keep their intermediates at these levels. Directories
left by the layout before 0.57.0 are not step directories, so a level such as 1
keeps them; use level 0 to remove them.

Without `--work-only`, `--retention-level 0` is an ordinary purge. Keeping
intermediates while removing public derivatives is not supported yet, because
the purge also removes the step contracts the next run would need to reuse
them, so any other level without `--work-only` is refused.

### Removing unused source snapshots

`--cache` removes unused executable-source snapshots and captured site settings
across the whole shared installation:

```bash
nro purge --cache --dry-run
nro purge --cache
nro purge --cache --force
```

This mode ignores all artifact selectors, including project, participant,
module, and workflow. It uses the BIDS and registry roots from the global site
configuration. It does not remove derivatives, logs, definitions, container
images, or downloaded dependencies, and it cannot be combined with `--logs`.

Cache cleanup is conservative. Any outstanding demand, attempt, worker,
scheduler submission, or queued or running ingestion defers collection for the
whole pool. Unknown registry state also preserves the cache. `--force` skips
the prompt but never overrides these checks, and the state is checked again
after confirmation. Old snapshots are not needed to assess derivative
freshness.

Normal requests and worker shutdown also try to clean the cache automatically.
A running process keeps its own source snapshot and site file, and a later
command can reclaim them after the process exits. Unknown entries and partial
capture directories are never removed automatically.

## `nro gc`

`nro gc` removes unclaimed files from nro's public derivative namespace and its
private WORK namespace. Registered artifacts and work directories are kept.

```bash
nro gc -P nptl -p t20 -m clean --dry-run
nro gc -P nptl -p t20 -m clean
```

`gc` accepts the same artifact selectors as `purge`. Selectors limit the
directories inspected. They never make a registered artifact eligible for
deletion. A bare invocation checks every project and module owned by the
current branch. Inherited branch data lies outside the branch's writable roots
and is never collected.

The command reports public and WORK files separately and asks for
confirmation. `-f`/`--force` skips the prompt, `--dry-run` reports without
deleting, and `--json` prints structured output. Collection refuses a scope
that has queued, running, or cancel-requested attempts. It checks the candidate
set again after confirmation and removes directories that the deletion leaves
empty.

Ownership is conservative. Artifacts with fixed outputs protect their exact
paths or filename prefixes. Artifacts that produce directories, and registered
work-item directories, protect their whole directory trees, because
third-party tools can create files that nro cannot predict. As a result, `gc`
removes orphaned lineages and unmatched files in shared directories, but it
leaves an unrecognized file inside an owned directory tree. Control records,
logs, and executable caches are outside the scope of `gc`.

## `nro freshen`

`nro freshen` recovers completed derivatives after an upstream artifact was
rebuilt by mistake, without rerunning work whose science did not change:

```bash
nro freshen -P climb -p c001 -m func clean --dry-run
nro freshen -P climb -p c001 -m func clean
```

The command validates matching work items in dependency order. It accepts a
stale item only when its current scientific contract, direct-input
fingerprints, dependency set, and recorded artifacts are all unchanged. It
refuses missing or corrupt artifacts, changed contracts or inputs, and active
attempts. When an upstream item is rejected, its selected descendants are
rejected too.

For each accepted item, `freshen` moves output timestamps past those of the
validated inputs and rebinds the completion records to the current upstream
generations. It does not advance artifact generations or change file contents.

An item can also be recorded as stale while its artifacts still validate as
fresh under the current assessment, for example after an admission compared
contracts incorrectly. The preview lists such an item as `REATTEST`, and
`freshen` records the current assessment for it without touching any file.
Run `freshen` before hotfixes that rewrite ownership receipts, so that they
see the corrected states.

Use it only to correct a wrong invalidation. After a scientific change, rerun
the work instead. A release that only changes how a parent's contract is
normalized does not invalidate its consumers, because contracts cite parents by
work-item key, so it needs no `freshen`.

By default the command pages through the validation report and asks for
confirmation. `--dry-run` stops after the preview, and `-f`/`--force` skips the
confirmation. `--json` prints structured output in either of those
noninteractive modes.

## `nro project rename`

`nro project rename OLD NEW` renames a BIDS project. Stop the project's demand
and active work first.

```bash
nro project rename climblab_multisession climb
nro project rename climblab_multisession climb --dry-run
```

The command opens a read-only preview in the pager and then asks for
confirmation. The preview lists every managed directory move and the affected
work items, ownership receipts, Workbench scenes, BIDSification records,
structured metadata, and definition files. `--dry-run` stops after the
preview, `-f`/`--force` skips the confirmation, and `--json` prints
machine-readable output. The command runs only from the registered main
checkout.

The command starts the central scheduler if it is not already running. Both the
preview and the rename run in the scheduler's Slurm allocation, not in your
login shell.

### What a rename changes

The rename covers the shared BIDS and WORK projects, the development BIDS and
WORK projects of every registered branch, project log directories, the
scheduler and branch registries, ownership receipts, BIDSification records,
Workbench scene metadata, markup, and BIDSification project routing.

Numerical scientific outputs are not rewritten. Indexed structured metadata in
derivatives and WORK that contains absolute project paths is translated, and
the registry updates its observations of those exact files. Work item
identities and current control contracts that depend on the project name are
translated, so existing artifacts keep their state under the new name.
Definition changes go through the managed definitions transaction and update
its integrity manifest.

### Requirements

Run `nro migrate -P PROJECT` before renaming. Migration materializes raw-data
links and repairs nonportable links in nro derivatives, and rename relies on
that. Rename inventories SQL artifact records and the fixed ownership and scene
namespaces, but it does not repeat migration's traversal of raw data or
scientific derivatives. Relative links stay valid because each project tree
moves as a unit.

Directory moves must be atomic on their filesystem. The command refuses
symbolic-link roots, an existing destination, active demand, active attempts or
resource steps, and active BIDSification for the source project.

### Preview, execution, and recovery

Until you confirm, the validated preview is kept in uncompressed private
control state. It survives a scheduler restart and does not expire. On
execution, the command checks that the branch topology, definitions, managed
roots, work-item count, guarded files and links, and active-work barriers still
match the preview. It then applies the prepared changes without repeating
discovery. Any relevant change makes the command fail, and you must preview
again. Successful execution or interactive cancellation deletes the preview.

Execution creates a recovery journal in the shared private control store and
backs up the scheduler registry, the branch registries, and the edited
metadata. A failure before the registry commit reverses the directory moves and
restores the edited state. Keep external readers and writers stopped until the
command completes.

## `nro migrate`

`nro migrate` brings source BIDS metadata and nro-owned derivative metadata up
to the current representation:

```bash
nro migrate -P PROJECT
nro migrate -P PROJECT --dry-run
nro migrate -P PROJECT -f
```

Pass several project IDs after `-P` to migrate them together. Omitting `-P`
selects every BIDS project. The command rejects the other scientific
selectors.

By default the command pages through a read-only plan and asks for
confirmation. `--dry-run` stops after the preview and `-f`/`--force` applies the
plan without a prompt. Before preparing the preview, the command starts or
joins the central Slurm scheduler. Starting it creates no scientific demand.

### What migration changes

Execution covers the selected source projects and their derivatives in main and
in every registered branch. It requires an idle worker pool. It makes these
changes:

* Removes obsolete `EventsFile` fields from source metadata.
* Converts durable contracts to field-level snapshots of source metadata.
* Updates integrity records without advancing artifact generations.
* When an older anatomical derivative links to a template inside a container,
  copies a versioned FreeSurfer `fsaverage` template into the project's hidden
  nro template namespace and replaces the link with a relative link inside the
  project.
* Replaces raw BIDS symbolic links with hard links when the target is on the
  same filesystem, and with metadata-preserving copies otherwise. Directory
  links become metadata-preserving directory copies.

A durable journal rolls back an incomplete file conversion and resumes an
interrupted registry update. See
[portable derivative provenance](../portable-provenance.md) for the reference
model and the limits of migration.

### Preview and execution

The scheduler writes the prepared file rewrites to uncompressed private control
state before it shows the preview. The preparation survives a scheduler restart
and does not expire. On execution, nro verifies each file or link it will
modify, without rescanning or reparsing the project. A changed target requires
a new preview. Unrelated files added after the preview are left for a later
migration. Successful execution or interactive cancellation deletes the
preparation, and a newer preview for the same projects and nro version replaces
an older one.

## `nro hotfix`

`nro hotfix` repairs private records written by a release with a known defect,
so that only the affected work is recomputed. Each hotfix has an identifier
that names the release it targets:

```bash
nro hotfix
nro hotfix HOTFIX -P PROJECT --dry-run
nro hotfix HOTFIX -P PROJECT
nro hotfix HOTFIX -P PROJECT -f
```

Without an identifier, the command lists the available hotfixes and their
summaries. With one, it previews the records it would repair and asks for
confirmation. `--dry-run` stops after the preview and `-f`/`--force` applies
the repair without a prompt. Pass several project IDs after `-P`; omitting
`-P` selects every BIDS project.

Like `nro migrate`, the command runs through the central scheduler and is
available only from the main installation. Applying a hotfix requires that the
selected projects have no queued or running attempts. A record-repair hotfix
changes no public derivative. The next request recomputes the work whose
records it removed.

A purge hotfix handles a defect that left corrupt outputs looking fresh. It
selects the affected work items, adds all of their downstream consumers, and
removes their public derivatives, WORK intermediates, and logs as
`nro purge --excluded` does. The preview, confirmation, refusal of active
attempts, and withdrawal of demand follow `nro purge`. Rerun the original
requests afterward to rebuild the purged work.

`v0480-afni-oblique-grid` is a purge hotfix. Before 0.48.0, nro could express
the AFNI warp and motion transforms for an oblique BOLD run on other cardinal
axes than AFNI used. This happened only for grids tilted close to 45 degrees.
The resampled 4D BOLD in each output space was then displaced far from the
registered boldref. The hotfix selects `func` work whose source BOLD or output
boldref has such a grid:

```bash
nro hotfix v0480-afni-oblique-grid -P PROJECT --dry-run
nro hotfix v0480-afni-oblique-grid -P PROJECT
```

`v0670-identity-parent-receipts` finishes the scheduler schema 30 migration in
public ownership receipts. Before schema 30, a scientific contract cited each
parent by a fingerprint of the parent's contract. That fingerprint depended on
the release that computed it, so a release that normalized a parent's contract
differently made every consumer look changed, and the next request reran them.
In December 2026 this reran `func` work for `climb` participant `c005` after a
release changed how `anat` contracts were fingerprinted. Contracts now cite
each parent by its logical work-item key.

The registry migration converts a citation only when it identifies the parent:
it equals the fingerprint of a recorded form of the parent's contract, or the
parent is fresh and the consumer read the parent's current generation or
artifact. Anything else is left unchanged, and that consumer becomes stale at
its next admission, as before. The migration keeps each replaced contract.
This hotfix then rewrites each ownership receipt whose citations equal a
replaced form of the same work item, writing receipts before it discards the
replaced forms. A receipt can be older than every replaced form, when an
admission before the migration rewrote the registry contract without writing a
new receipt. Since 0.67.1, such a receipt is converted when the migration's
rules identify each parent it cites from the current registry and the result
equals the registry's citations. It skips work items with an active attempt and receipts that
changed after the preview, and keeps the replaced forms of any work item whose
receipt it could not locate or read, so a later run can retry them. It recomputes nothing and changes no work-item state. Run it
after installing the release that brings schema 30. If an earlier admission
marked valid work stale, run `nro freshen` for that work first, because a
receipt whose parent is not fresh can only be matched by a recorded parent
fingerprint:

```bash
nro hotfix v0670-identity-parent-receipts -P PROJECT --dry-run
nro hotfix v0670-identity-parent-receipts -P PROJECT
```

`v0545-networks-packaged-references` completes the 0.54.2 migration to
packaged network-labeling references. That migration did not reach the
scientific contracts that admission compares, so the next request for a
`networks` item marked it and its consumers stale. The hotfix rewrites each
`networks` contract to its migrated form, using the resolved configuration
stored with the item's completion, and updates the citations of its consumers.
An item marked stale for this reason becomes fresh again when its receipt is
scientifically equivalent to the migrated contract, its completion is the
current generation, its published files are unchanged, and its parents are
fresh. Receipts are then rewritten from the registry. A receipt is also
rewritten when it differs from what the receipt writer would record now,
ignoring timestamps; since 0.54.6 a repeated preview therefore reports no
receipts once they are current. Run it after installing 0.54.5 and before
submitting new requests:

```bash
nro hotfix v0545-networks-packaged-references -P PROJECT --dry-run
nro hotfix v0545-networks-packaged-references -P PROJECT
```

`v0724-isc-definitions` restores the isc definition that freshness checks
before 0.72.3 removed from recorded `isc` contracts. Planning records the
matched tasks, stimulus columns, and timing resolution as
`processing.isc_definition`; the scientific contract kept them, but the
work-item contract and its completion lost them. Without them, `isc` items
became stale with "Could not reassess selected raw run universe", and the next
replan would rerun them. The hotfix copies the definition from each item's
scientific contract into its work-item contract and, when the completion
matches that contract, into the completion, recomputing both fingerprints. An
item marked stale for the missing definition becomes fresh again when its
completion is the current generation, no attempt is active, its published files
are unchanged, and its parents are fresh. Run it after installing 0.72.4 and
before submitting new `isc` requests:

```bash
nro hotfix v0724-isc-definitions -P PROJECT --dry-run
nro hotfix v0724-isc-definitions -P PROJECT
```

## `nro publish`

`nro publish` copies the public outputs of a completed request into a new
dataset directory:

```bash
nro publish REQUEST_ID /destination -P PROJECT
```

The command assesses the request and copies its terminal public files to a
staging directory. It verifies checksums, embeds recursive provenance, and
checks the source generations again before publishing. The destination must not
exist yet. The source root comes from the global site configuration.

The published dataset includes `dataset_description.json` and
`.nro-publication.json`. If the external BIDS validator is on `PATH`, the
command runs it, and `--no-validate` skips it. Publishing creates a snapshot. It
does not claim that every working derivative format passes the BIDS validator.
Inspect the published files and the validation output before you distribute the
dataset. The command does not upload anything or create a release.
