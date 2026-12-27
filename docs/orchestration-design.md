# Orchestration design

This page is for developers who change the planner, scheduler, registries,
workers, or runner. It describes how those parts divide responsibility and which
rules they must keep. [Running derivative workflows](orchestration.md) covers the
same system from a user's point of view, and
[Work-item planning and execution](work-item-lifecycle.md) defines the records
that pass between the parts. Shared vocabulary is defined in
[Core concepts](concepts.md).

## Code layout

The scientific modules are `anat`, `func`, `clean`, `dynconn`,
`microparcellation`, `networks`, `fcgradients`, and `contrasts`. One closed built-in catalog
collects the metadata the planner needs about each of them. Each scientific
package builds its own work items, and the central planner walks dependencies
across modules.

Reusable implementation primitives live in `nro/engine`. They are grouped by
responsibility: BIDS and path handling, serialization, image IO, template and
FreeSurfer discovery, registration measurements, and runner-integrated image
operations. A scientific `module.py` composes these primitives into its own
workflow and should contain only decisions and operations specific to that
module. Lab-wide planning, state, and workers stay in `nro/orchestration`.

## Configuration resolution

`nro/definitions/store.py` resolves configurations and workflows from the
external [definitions store](definitions.md). The store's `configs/` directory
has one directory per configuration class, and workflows live in `workflows/`.
Processing requests name configurations and workflows by identifier. `nro site`
selects the store root.

A module configuration contains only that module's local parameters. A workflow
selects configuration IDs, and that selection supplies the upstream lineage.

Each class has a complete base in nro's packaged `main_<CLASS>.yml`. An
optional external `main` override is overlaid on that base, and then the
selected named YAML file is overlaid on the result. There is no Python map of
configuration defaults. The registry snapshots the workflow and the fully
resolved values for each class. Module processes read those immutable runtime
values directly, with no second merge and no other configuration source.

## Lineages and derivative directories

Module lineages form a DAG that does not depend on participant work items.
Equivalent lineages reuse the same derivative directory. Changing a definition
creates a workflow revision.

Each module writes below
`derivatives/nro/MODULE/CONFIG_ID-LINEAGE_DIGEST/`. The digest is computed from
the configuration ID and the complete upstream lineage, so it does not depend on
registration or discovery order. Because `anat` and `func` have separate
lineages, functional variants can reuse identical anatomy without mixing their
files.

## Work-item identity

A work item is identified by its project, module, module-lineage ID,
participant, and applicable BIDS entities. From `clean` onward, the entities
include one space and one smoothing value. Space and smoothing are request
entities. They do not belong to the configuration or to the directory name.

A revision fingerprint covers the module, the configuration fingerprint, the
entities, and the explicit contract version. Source-code hashes are not inputs
to identity or freshness.

The implementation stores the identity in `WorkItemIdentity`. A `WorkItemSpec`
bundles it with a `WorkItemContract`, an `ExecutionRecipe`, and a
`ResourceRequest`. The contract records output topology, dependency topology,
entities, configuration, substantive direct inputs, and explicit processing
policy. The registry's work-item and completion tables store its normalized
form in the `artifact_contract` field.
[Work-item planning and execution](work-item-lifecycle.md#the-work-item-specification)
describes each record and which changes make an output stale.

The command belongs to the execution recipe. Reformatting it does not make a
derivative stale. Replanning an unchanged contract updates the recipe for future
attempts, while an attempt that has already been claimed keeps the recipe it
captured when it started.

The interpreter in a recorded command is not part of the recipe's meaning.
Installation may replace a dependency environment while work is queued, so
each claim runs an nro command with the current environment of the
installation that owns the recorded interpreter. That installation is the
nearest parent directory whose `.nro-installation.json` names it as the
checkout.

## Requests with several runs or targets

Some work items depend on a set of runs. `input_filter` belongs to the
microparcellation configuration. The planner discovers the raw BOLD runs,
applies the filter, and builds every run-level preprocessing and cleaning work
item the selected runs need. The participant-level work item then depends on
the complete selected set. Adding or removing a matching run changes that set
and requires replanning.

Space and smoothing pairs are created on demand. The planner does not enumerate
every possible pair. A request creates only the cross-product it asks for, which
defaults to `fsnative` and `2mm`. A later request can add another pair without
changing or rerunning the pairs that already exist. `func` stays shared because
one run work item publishes every supported space. Each `clean`, `dynconn`,
`microparcellation`, and `networks` work item represents exactly one pair.

## Registries and the control store

A shared deployment has one site-wide private control store. It holds one
scheduler registry and one scientific registry per registered branch:

```text
CONTROL/
    shared/
        branches.json
        scheduler/registry.sqlite3
        cache/
        ingestion/
        promotions/
    branches/
        main/registry.sqlite3
        dev/registry.sqlite3
        <branch-id>/registry.sqlite3
```

Source projects and participant directories are discovered separately from
derivative planning. Branch registries hold compiled scientific contracts,
workflow lineages, and observations. Only the scheduler registry holds demand,
attempts, workers, and submissions. Because all of that lives in one place,
concurrency limits and reusable worker capacity apply across simultaneous
requests from different projects and branches.

Each registry layout has its own schema marker. The markers validate structure
and play no part in scientific freshness. Shared maintenance migrates schemas
at or after the supported baseline. Older private state is rebuilt from durable
public ownership records. Reconstruction starts from receipts that are backed by
outputs, and it keeps a missing ancestor only when it is part of a surviving
artifact's dependency chain. Maintenance keeps rollback state until the
replacement registries pass integrity and identity checks. The
[migration contract](registry-migrations.md) derives each supported schema from
an immutable baseline and a restricted, ordered list of changes.

`Registry` is the only connection and transaction facade. Focused internal
operations handle work-item registration, demand reconciliation, and status
projection. They receive a connection from the facade and cannot open, commit,
or roll back connections themselves. Splitting registry logic into smaller
operations therefore cannot create competing lock or rollback authorities.

## The controller

An automatically managed controller is the only long-lived client of the shared
scheduler database. Checkout processes may compile scientific state into their
own branch registries, which hold no attempts or worker-pool state.

On a Slurm site, commands that produce work submit the controller as a Slurm
job. Local deployments run it directly. User commands and workers talk to it
over TCP. Retryable requests and their responses are written to SQLite before
they run, so a replacement controller can replay a request that was never
resolved. Atomic launch election and fencing let only the current controller
act.

Short worker requests, such as claims, attempt updates, and pool-expansion
requests, run together on one thread. The controller collects them for up to
50 ms and runs them in one transaction, which registers each request, applies
it, and stores its response. A batch stops taking requests after 250 ms of
work. The controller answers only after the transaction commits. If it stops
first, nothing from the batch is recorded, and each worker sends its request
again to the replacement under the same identity. Completions, successor and
adaptive capacity requests, and ingestion keep separate transactions because
they inspect shared storage or call Slurm between them. Within a batch, events
that release capacity, such as finished attempts and closing workers, run
before claims. Worker check-ins and the shutdown, cancellation, and
attempt-summary polls join the same batches. They keep their deadlines: a poll
whose worker has stopped waiting is answered without touching the registry.

Requests go before background work. Maintenance, allocation reconciliation, and
capacity planning take the registry only when no request thread is waiting
for it. A background thread that has waited 5 s goes next, so it cannot
starve. Each maintenance step is a separate short transaction, so maintenance
lets waiting requests in between steps.

The controller uses rollback journaling and short transactions. No transaction
spans scientific computation, Slurm waits, network waits, or bulk filesystem
work. Queueing at the controller has no timeout, but communication with a live
controller does. Commands show a small progress indicator while they wait.

The controller holds SQLite's file lock in exclusive mode for its whole session,
so each transaction skips a lock round trip on the shared filesystem. While a
controller runs, no other process can open the scheduler database, including
`sqlite3` and read-only inspection. The database stays in rollback-journal mode.
Write-ahead logging would need every opener to use exclusive locking too,
because its shared-memory index is unsafe on NFS.

After relevant changes, the controller publishes a JSON read model in parts. A
small atomic manifest points to a reusable static work-item graph and to the
current dynamic execution state. Cached status reads join those parts without
starting the controller or opening SQLite. Bounded mutations go through the
live controller or a fenced local one-shot coordinator. `run` may submit the
scheduler, which runs pinned planning in an isolated child process. Workers may
restart a scheduler that their active work needs.

The registry keeps current state, not an unbounded execution history. Scheduler
maintenance keeps active demand, owned derivatives, unresolved diagnostics, and
the dependency closures of each. It removes superseded attempts and finished
allocation records. Request handles that can still be published keep their
terminal identities but not their full execution graphs.

The controller exits after attempts, workers, submissions, and pending requests
have been idle for the configured grace period, which defaults to 12 hours.
Installation and repair stop it through a deliberate shutdown barrier before
they start offline maintenance.

### Renewal before the time limit

A controller renews itself instead of running until Slurm ends its job. After
75% of its time limit, if any request, attempt, worker, submission, or capacity
request is outstanding, it submits a successor under its own user, written from
the site's current scheduler settings, so changes to `slurm.scheduler` take
effect at the next renewal. The successor uses the handoff described for
`nro stop --user`: when it starts, the old controller stops serving and
transfers its launch claim. Only the startup work that needs the registry,
such as replanning, remains between the two. If the successor is still queued
10 minutes before the limit, the old controller transfers the claim to it
anyway, so clients wait for that job rather than submitting another. A
successor that ends before it takes over is retried 10 minutes later, up to
three times. With nothing outstanding, the controller exits instead of
renewing, and the next client starts a new one. A controller that stops,
exits idle, or reloads cancels its queued successor. The default limit is 8 hours on the `john` partition.

Clients start a controller when none holds the launch claim. If three
controllers in a row end before they serve, launches back off for 5 minutes,
doubling with each further failure up to an hour, and `nro status --scheduler`
reports the failures and the next attempt.

A client keeps one connection open while the controller works on its request
and resends the record only after that connection ends. A record of a megabyte
or more polls at most every 30 seconds. A copy that arrives while the first is
still being registered gets a pending answer without being encoded again.

The controller log records the controller's memory at startup and every 10
minutes. It also records any status snapshot that takes 10 seconds or more,
with the time spent in each phase, any request whose registration takes a
second or more, and any hold of or wait for the registry session that lasts 5
seconds or more, with the thread and code that held it.

### Live reloads

`./install --maintain` replaces a running controller's code without stopping
the pool. The installer writes the new scheduler binding and sends a
`server_reload` request. The controller finishes the requests it is running,
marks its lease as reloading, closes the registry, and execs the installed
release in the same process, Slurm job, and launch claim. While the lease is
reloading, clients wait for it and never start another controller. The reload
request is never written to the inbox, because a replay would reload the new
controller again.

A reload has no time limit. The new controller keeps the reloading lease's
heartbeat fresh, together with its current phase, until it activates, so a
long migration holds the pool for as long as it runs. Only the exec itself,
before the new process can heartbeat, is covered by a fixed grace period of
2 minutes. If the heartbeat stops, for example because the process died or its
Slurm job ended, the lease expires and clients start a replacement as usual.
`nro status --scheduler` shows the phase and how long the reload has taken.
A heartbeat shows that the controller is alive, not that a migration is making
progress; cancelling the Slurm job ends a reload that is stuck.

During the hold the registry is closed and no work is handed out. Worker
completions and other retryable requests wait in the inbox, outside the
registry, and the new controller replays them after it activates. Short
polls return their fallback answers, and running attempts continue in their
workers.

The new controller migrates the scheduler registry if the release changes its
schema. The migration runs on a copy. Before the copy replaces the registry,
the controller compares the copy with the original for every queued, running,
or cancelling attempt, on the values a completion is checked against: the
attempt's revision fingerprint, its work item's revision fingerprint, artifact
fingerprint, and generation, the generations and states of its pinned
upstream items, and pending artifact mutations
(`nro/orchestration/migration_inflight.py`). If any value differs, the
migration would make those completions fail, so it is discarded and the reload
rolls back. The controller then starts as usual: it replans active work for
the new release and publishes a normal lease. If it fails before a migration
commits, it writes `service/reload-failed-<token>.json` and execs the previous
command, which keeps the lease fresh until it activates on the unchanged
registry, and the installer restores the previous binding. After a migration commits, only the
new release can read the registry, so the controller releases its lease and a
replacement starts from the new binding.

Workers continue across a reload. Each worker message carries a worker protocol
version and the shell's source digest. The controller accepts its own protocol
version and the previous one, so an old shell can heartbeat, complete, and
release its attempt. When an old shell asks for new work, the controller
answers `upgrade`, and the shell execs the installed release's worker with the
same allocation, worker ID, fencing token, and event sequence. A running
attempt is never interrupted: claims happen only between attempts, and each
attempt runs from the source pinned when it was claimed. Workers from releases
before the protocol existed get no new work and exit when idle.

## Private files outside SQLite

SQLite holds the private scientific and scheduling facts. A few files remain
outside it because they cross a process, bootstrap, or filesystem-transaction
boundary:

- the branch catalog and installed-release binding, which locate the databases
  before a controller can open them;
- immutable workflow, site, and source snapshots, which pinned subprocesses read
  as execution inputs;
- the atomic status snapshot, which supports fast observation while no
  controller is running;
- logs and runner ledgers, which explain execution and support step-level
  resumption; and
- ingestion and promotion journals, which recover multi-file publication
  operations that a SQLite transaction cannot roll back.

None of these files duplicates the record of a completed work item. nro has no
private completion-manifest tree, and requests live only in the scheduler
database with no per-request JSON archive.

## Freshness and completion records

The filesystem is the authority for current artifacts. The database is the
authority for orchestration history. A successful attempt stays successful in
the history even if its output later becomes stale, and a past failure does not
override a later fresh assessment. Cancellation applies to demand and attempts,
never permanently to a work item. The
[state axes](work-item-lifecycle.md#independent-state-axes) list each kind of
state the registry tracks.

Every completed work item gets one normalized database record. It holds the
exact resolved configuration and lineage, the direct source inputs, the required
upstream generations, the public output inventory with integrity records, and
provenance for the command, implementation, attempt, and completion. The
completion row and its input, output, and private-artifact rows commit in the
same transaction as the new generation. With no private completion file, nothing
can race the database or outlive the registry identity it describes.

Public module manifests are scientific outputs. They index variable output sets
and give downstream tools portable metadata. Public paths use BIDS URIs or typed
site-resource identities, and absolute paths appear only in execution contexts
and private scheduler state. Converting ownership records changes only their
representation. It refreshes integrity evidence for the changed files and leaves
contracts, generations, and dependency edges alone. See
[portable derivative provenance](portable-provenance.md).

Registration rejects two distinct work items that claim the same public output.
Fixed-output contracts may share a directory when their exact filenames do not
overlap. A prefixed contract owns its whole filename namespace, including files
listed by a variable-output completion index.

Missing private `WORK` intermediates do not make an intact artifact stale.
Inside a module run, a missing intermediate does not by itself rerun the step
that produced it or any of that step's dependents. The runner regenerates a
missing intermediate only when a step that must run reads it. The regenerated
step is an ordinary run, so its dependents run as well. Changed private
intermediates that still exist, changed direct inputs, changed upstream
generations, and missing or changed products all count as freshness evidence.

A directory step, such as TOPUP, declares only a manifest, but later steps read
files inside its directory. The runner treats those files as produced by the
directory step: a step that must run and reads one makes the directory step
run, a rerun of the directory step reruns its readers, and pruning keeps the
directory until its readers have finished. These links are not dependency
edges in the stored step contract, so adding them changed no existing
contract.

The runner identifies intermediates by location: any declared output under the
attempt's private `WORK/PROJECT/derivatives/` root. Without an execution
context, as in a direct module invocation, every output is treated as public.

## The runner

Each module creates one `Runner`, and that runner creates and owns the module's
`RunnerGraph`. Step factories sit outside `Runner`. A factory receives the
inputs for one operation and returns an immutable `Step`. A larger named stage
may return an immutable `StagePlan`, which holds an ordered tuple of steps and
typed references to their downstream products. The module's `build_module()`
function is the only place that passes these declarations to
`Runner.add_step()` or `Runner.add_steps()`. Factories and stage planners never
change a runner as a side effect. Freezing the graph also rejects two internal
steps that produce the same path.

`Runner.execute()` freezes the graph before it checks freshness. Artifact state
can make a declared step run or skip, but it can never add, remove, or redirect
a step. Every resumable step declares a nonempty set of exact inputs and
outputs. One step may contain several child commands only when they form a
single atomic artifact operation with one freshness and recovery boundary.

Producers of variable directories share one atomic directory lifecycle. A module
may clear a directory that it owns exclusively. When several space and smoothing
work items share a subject directory, the module clears and validates only the
files owned by the target prefix, then writes a target-specific breadcrumb.

The persisted runner contract keeps the declared topology separate from the
records of successful steps. The runner saves the topology before execution and
commits each step's record once that step completes or passes its freshness
check. An interrupted module therefore keeps proof of the steps it finished, and
failed or unvisited steps are never treated as complete. Nodes and edges cannot
depend on artifact freshness.

Each successful node records its explicit scientific parameters and a
normalized signature of any external command. When one node's scientific
declaration changes, the runner reruns that node and invalidates its
descendants. Independent nodes stay fresh. Presentation changes, such as a new
step label or an equivalent long-option spelling, do not invalidate outputs.

Runner contracts do not depend on where WORK is stored. Paths below the
private derivative root are recorded as `$NRO_WORK/` paths in declared inputs
and outputs, in step IDs derived from output paths, and inside command
signatures, including paths embedded in larger arguments such as container
bind specifications. Contracts written with absolute WORK paths are translated
when read. Because their command signatures cannot be recomputed, a translated
step accepts the current command signature once, and the runner stores it in
the current form when it next rewrites the contract.

The runner places intermediates. Every module declares its work root with
`Runner.declare_work_root`; a runner with an execution context refuses to
execute without one. The module names each step's directory with a stable key:
`Runner.work_directory(key)`, or the `WorkDirectories` expander that
`declare_work_root` returns for builders that do not hold the runner, returns
`<work root>/<key>/`. Keys need only be unique among the steps of one graph,
so alternative producers in different configurations may share a key. The
frozen graph rejects intermediates outside a step directory and keys shared by
two steps.

Because each directory has one owner, the runner manages it as a unit. It
clears a step's directory before the step reruns, unless the step sets
`reset_directory=False`, so files left by an earlier producer do not survive.
It also removes directories that the attempt's retention level does not keep;
the retention policy names the module by the prefix of the work item key.

Some tools need one working tree across several steps. The HCP stages behind
anatomical MSMAll, for example, read and extend one study directory.
`Runner.share_work_directory(key)` lets every step that writes below `key` own
it together. The runner never clears a shared directory before a step runs, so
each step must clean the parts it rewrites. Pruning removes the directory only
after all of its steps have run in the attempt and their dependents have run or
been skipped.

A module that moves its files supplies a function that maps old `$NRO_WORK/`
paths to new ones, so saved contracts keep matching. Steps with moved paths
accept their current command and parameter signatures once, as after a
project rename.

A change in source BIDS state may establish a new topology contract. A code edit
alone cannot. Module completion fails if a planned node was neither executed nor
skipped, if a step did not receive an exact freshness decision, or if declared
outputs are missing. Modules must declare scientific parameters on the steps
that use them. The runner cannot silently add a configuration file as an input
to every node.

## Workers and Slurm

Slurm jobs are reusable foreground workers. Each one asks for compatible ready
work items through ordered scheduler events and supervises one module
subprocess at a time. A claim returns a typed `ExecutionEnvelope`, and an
`ExecutionLauncher` creates and supervises the subprocess. Workers renew leases
and check for cancellation through direct scheduler requests, and they stop the
whole subprocess group when told to. Their request records stay available for
replay until the scheduler commits them. Neither a worker nor its scientific
subprocess can open the scheduler database.

Workers drain before their wall time runs out and ask the controller for
successor capacity. The registry enforces the separate general and GPU
concurrency limits. The number of queued Slurm jobs does not. If an allocation
still expires while it runs an item or resource step, the scheduler records the
interrupted attempt and returns the work to the right ready queue. It does not
mark the work item as timed out or cancel its descendants. The same happens when
a signal reaches the worker while a command runs, even if the command traps
SIGTERM and exits with some other status.

The scheduler writes a new worker script for each successor, OOM retry, and pool
expansion. Wall time, CPUs, idle timeout, and drain time come from the current
site settings, and the source comes from the active scheduler binding. Only the
Slurm partition and account carry over from the requesting worker's profile. A
scheduler restarted by a worker also reads the current binding, so changes to
`slurm.scheduler.*` take effect at the next scheduler allocation. It always
runs the installed release, even when the worker started under an older one.
If the binding cannot be read, for example while maintenance changes it, no
scheduler is submitted and the worker retries later. The scheduler would refuse
to start from any other source.

A confirmed OOM raises the work item's memory tier geometrically, up to the
request ceiling. Workers at a higher tier may take lower-tier work items.

## Commands that observe or change state

`log` only observes. By default, `status` reads the last atomic scheduler
snapshot. `status --update` goes through the live controller or a fenced one-shot
coordinator. It runs an authoritative assessment, updates the registry, and
publishes a new snapshot, and it can cancel an attempt whose registered contract
is obsolete. `run` and worker events also assess artifacts and grow the worker
pool.

The scheduler serves requests from threads of one Python process, so a long
assessment in a thread would compete with worker check-ins for one interpreter.
Assessments of 200 or more work items therefore run in child processes inside
the scheduler's allocation. The scheduler captures a snapshot under the registry
lock, splits it into independent dependency components, evaluates groups of
components in the children, and applies the merged result under the lock. Three
of `slurm.scheduler.cpus` stay with the main process and the planner, and the
rest set the number of children, with at least one. If the registry changes
before the result is applied, the retry re-evaluates only the components whose
captured records changed.

`set`, `stop`, `purge`, and `publish` are explicit mutation commands, each with
its own job. `scene` discovers files directly and does not need a live
controller. `render` uses the same discovery and then runs Workbench's headless
image renderer.

`publish` freezes a satisfied request into a new standalone derivative dataset.
It stages copies or reflinks, embeds recursive provenance that does not depend
on the workflow, verifies the copied content and live generations, optionally
validates the BIDS structure, and renames the staging directory atomically. It
never overwrites an existing destination.

## Rules enforced by tests

The test suite checks that these design rules hold:

- there is exactly one `Runner` class and one `RunnerGraph` engine;
- graphs are created only inside `Runner`, and the DAG changes only in each
  module's `build_module()` function;
- step factories return one `Step`, and named stages return immutable
  `StagePlan` values, without changing a runner;
- focused registry operations use connections owned by the caller and cannot
  connect, commit, or roll back;
- scientific modules run no subprocess outside the runner;
- no resumable step lacks outputs;
- downstream scientific modules do not find derivative members with globs;
- there are no public configuration paths or alternate stores;
- the module catalog is closed and explicit, and work-item planning stays in
  each module;
- work-item specifications and worker execution envelopes are typed;
- claimed attempts keep immutable execution recipes, and later attempts use the
  current recipe;
- each registry family has one generated schema with explicit ordered
  migrations; and
- request sharing, cancellation, lease recovery, OOM escalation, freshness,
  multirun expansion, and atomic publication behave as described here.
