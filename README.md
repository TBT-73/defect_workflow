# The defect workflow (`dwf.py`)

`dwf.py` searches a host crystal for point defects that could work as colour centres. A good
colour centre has a spin-triplet ground state and an optical transition that stays on the defect,
as the NV centre in diamond does. You give the workflow a host crystal and a list of dopant
elements. It builds every candidate defect, screens them all with cheap calculations, and spends
expensive calculations only on the few that pass. For the defects that come through, it works out
their formation energies, their charge transition levels, the zero-phonon line (ZPL) of their
excitations and their luminescence lineshapes.

The calculations use two programs. CASTEP does the density-functional theory (DFT). MACE, a
machine-learned interatomic potential, does the cheap structural work: it relaxes thousands of
candidate structures, and searches for distorted ground states, before CASTEP looks at them.

Everything is in one Python file, `dwf.py`, which has two parts. The second part is the workflow
itself, which this README describes. The first part is a job runner. It prepares each CASTEP job,
decides how many cores and how much time the job needs, submits it to the queue, waits for it and
restarts it if it runs out of time. The runner can also be used on its own, without the workflow;
`README_runner.md` describes it.

Two other documents go with this README. The flowchart, `defect_workflow_flowchart_A1.pdf`, shows
the whole workflow on one page. The report, `dwf_workflow_report.pdf`, explains the reasoning
behind each step in more depth than this README does.

---

## Contents

1. [The workflow in outline](#the-workflow-in-outline)
2. [Getting started](#getting-started)
3. [How a run behaves](#how-a-run-behaves)
4. [How the jobs run](#how-the-jobs-run)
5. [The command line](#the-command-line)
6. [What the workflow writes](#what-the-workflow-writes)
7. [The phases step by step](#the-phases-step-by-step)
8. [Settings reference](#settings-reference)
9. [The other input files](#the-other-input-files)
10. [Testing so far, and what to check on a first run](#testing-so-far-and-what-to-check-on-a-first-run)

---

## The workflow in outline

The workflow is a funnel. It starts with every defect it can build, which for a large screen is
several thousand candidates. Each stage costs more per defect than the one before, and each stage
removes the defects that cannot be what you are looking for. The expensive calculations at the end
are only spent on a handful of defects.

The work is divided into six phases, A to F.

| Phase | What it does | Folder |
|---|---|---|
| A: the host | Converges the CASTEP settings, relaxes the host crystal, finds its band edges and dielectric constant, and works out the reference energies of the elements. Everything later depends on these. | `A_host/` |
| B: the candidates | Builds the list of candidate defects, relaxes every one of them with MACE in a range of supercell sizes, and uses those relaxations to choose the supercell that phase C screens in. | `B_candidates/` |
| C: the screening | Relaxes every candidate with cheap CASTEP settings, keeps the ones that are low in energy and have the properties you ask for, searches for their lowest-energy structures, and calculates the excited states of those with a triplet ground state. | `C_screen/` |
| D: production runs | Recalculates the defects that passed phase C with the full production settings: their ground states in every charge state, and the ZPLs of their excitations. | `D_production/` |
| E: thermodynamics | Works out formation energies, charge transition levels and the Fermi level, and decides which excitations are worth a lineshape. | `E_thermo/` |
| F: lineshapes | Calculates the luminescence lineshape of each chosen excitation, first in a simple one-dimensional model and then, optionally, from all of the defect's phonons. | `F_lineshape/` |

Each phase is made of steps. Every step has a label, such as `C3`, and a short name, such as
`filter`. You can use either one on the command line. The steps run in this order:

| Label | Name | What the step does |
|---|---|---|
| A1 | `converge` | Converges the k-point grid and then the plane-wave cut-off on the primitive cell. |
| A2.1 | `relax` | Relaxes the host's lattice and atoms. |
| A2.2 | `bands` | Finds the valence band maximum (VBM), the conduction band minimum (CBM) and the band gap. |
| A2.3 | `dielectric` | Calculates the static dielectric constant, which the charge corrections need. |
| A3.1 | `ref_phases` | Calculates the energies of the host and the pure elements at the cheap screening settings. |
| A3.2 | `ref_limits` | Works out the chemical-potential limits from those energies, for the screening. |
| B1 | `generate` | Builds the list of candidate defects. |
| B2 | `scan` | Relaxes every candidate with MACE in a ladder of supercell sizes, and finds the size each one needs. |
| B3 | `choose` | Removes high-energy arrangements and duplicates, and chooses the screening cell. |
| C1 | `prerelax` | Builds every candidate in the screening cell and pre-relaxes it with MACE. |
| C2 | `screen` | Runs one cheap CASTEP relaxation for each candidate and charge state. |
| C3 | `filter` | Keeps the candidates that are low in formation energy and have the properties you ask for. |
| C4 | `distort` | Distorts each survivor in many ways and relaxes the distortions with MACE. |
| C5 | `drelax` | Relaxes the most promising of those distorted structures with CASTEP. |
| C6 | `rank` | Ranks the structures and chooses each charge state's ground state. |
| C7 | `spread` | Measures how far each survivor's defect levels spread across k-points. |
| C8 | `electronic` | Chooses the electronic cell, the supercell that C9 and phases D to F use. |
| C9 | `excite` | Calculates the excited states (ΔSCF) and keeps the defects with a usable excitation. |
| C10 | `validate` | Optional. Tests how big an error the screening cell makes. |
| D1 | `relaxations` | Relaxes each remaining defect in every charge state with the production settings. |
| D2 | `zpl` | Calculates the ZPL of each excitation with the production settings. |
| E1.1 | `phases` | Relaxes the competing phases with the production settings. |
| E1.2 | `limits` | Works out the chemical-potential limits. |
| E2 | `corrections` | Works out the charge corrections. |
| E3 | `formation` | Works out formation energies, transition levels and the Fermi level. |
| E4 | `interest` | Chooses the excitations that go on to phase F. |
| F1 | `ccd` | Calculates the one-dimensional configuration-coordinate diagram and lineshape. |
| F2 | `lineshape` | Optional. Calculates the lineshape from all of the defect's phonons. |

The sections under [The phases step by step](#the-phases-step-by-step) describe what each step
does, why it is there, and which settings change it.

---

## Getting started

### What you need

- **Python 3.9 or later**, with `numpy`, `scipy` and `ase`.
- **spglib**, which finds the crystal's symmetry. Steps B1, B3 and C8 need it.
- **pymatgen**, which builds the phase diagrams for the chemical-potential limits (A3.2 and E1.2),
  compares structures (C3 to C6) and guesses oxidation states (C4).
- **ShakeNBreak**, which makes the distorted structures in C4.
- **matplotlib**, which draws the plots of E3 and phase F.
- **doped**, which finds the most compact supercell for each size in B2. Without it, the workflow
  uses n × n × n copies of the primitive cell, or the shape you give with `transform`.
- **mace-torch**, for the MACE steps (B2, C1 and C4). It must be installed in the Python that runs
  `dwf.py`, which downloads the foundation model, and in the Python that the MACE jobs run. F2's
  defect models need version 0.3.15 or later, and their training jobs are best run on a GPU. If
  you set `mace : false`, MACE is not needed.
- **CASTEP**, and a batch system. Slurm is the default. Other schedulers can be used by setting
  `submit_cmd` and `status_cmd`.

Two things are optional:

- **pymatgen-analysis-defects** finds the Voronoi interstitial sites that B1 can put atoms on.
- **A Materials Project API key** lets the workflow fetch the competing phases itself
  (`phases_from : doped`). This needs doped 3 and pymatgen 2026.9.23 or later, and so Python 3.11 or
  later. Older pymatgen cannot read the Materials Project's replies, and doped 2.x accepts only the
  legacy keys, which the Materials Project stopped serving in September 2025.

On a cluster whose compute nodes cannot see your home folder, such as Cirrus or ARCHER2, put the
Python environment on the `/work` file system, because the MACE jobs run on the compute nodes.
Reaching the environment through a link in your home folder is fine: `dwf.py` follows the link
and gives the jobs the `/work` path. With `<project>` your project code, an environment can be
made like this:

```bash
module load PrgEnv-gnu cray-python
python -m venv --system-site-packages /work/<project>/<project>/$USER/dwfenv
source /work/<project>/<project>/$USER/dwfenv/bin/activate
pip install ase spglib pymatgen shakenbreak matplotlib mace-torch doped
```

If you don't give a MACE job template (`mace_jobscript`), the MACE relaxations run on the machine
where `dwf.py` runs. That is fine on a workstation. On a cluster it is not, because B2 relaxes
every candidate in every supercell size, so give the template and let the relaxations run on
compute nodes. In the same way, give `model_jobscript` so that F2's model trainings and phonon
calculations run as jobs.

### A project is two files

A project is a pair of files with the same name, which `dwf.py` reads together.

- **`NAME.parameters`** holds the science: the host, the dopants, the supercells, and the
  thresholds each step uses.
- **`NAME.run`** holds how the jobs run: the job templates, cores, walltimes and queues.

Both files are written like a CASTEP `.param` file, one `keyword : value` per line. The
[Settings reference](#settings-reference) lists every keyword and says which file it goes in. If a
keyword is in the wrong file, `dwf.py` stops and tells you where it belongs.

### The example project

The folder `example_CaO_Sb/` holds a complete project, `CaO_screen`. It screens calcium oxide
(CaO) for colour centres in the way that Davidsson et al. did with ADAQ. It takes every single
defect of the host and of 33 dopants (the s- and p-block elements from H to Bi, without the noble
gases He, Ne, Ar and Kr), puts interstitials on the Voronoi sites, and pairs these defects up to
8.5 Å apart. That gives 4,709 candidates. The project is set up for UCL's Young cluster (young-ng).

| File | What it is |
|---|---|
| `CaO_screen.parameters` | The project's science, with a comment on every setting. |
| `CaO_screen.run` | How its jobs run on Young, with a comment on every setting. |
| `CaO_prim.cell` | The host's primitive cell (rock salt). A2.1 relaxes it. |
| `CaO.param` | The production CASTEP settings (PBE). A1 sets the cut-off. |
| `CaO_ncp.cell`, `CaO_ncp.param` | The settings for the dielectric calculation (A2.3), which needs norm-conserving pseudopotentials and fixed occupancies. |
| `young_ng.sh`, `young_ng_mace.sh`, `young_ng_gpu.sh` | Job templates for Young: the CASTEP jobs, the MACE jobs on CPUs, and the MACE and model jobs on its A100 GPUs. |
| `cirrus.sh`, `cirrus_mace.sh`, `cirrus_model.sh` | Templates for Cirrus: the CASTEP jobs, the MACE jobs, and the model jobs. Cirrus has no GPU nodes, so its model jobs run on CPU cores. |
| `archer2.sh`, `archer2_mace.sh` | The CASTEP and MACE templates for ARCHER2. |

The project takes its competing phases from the Materials Project (`phases_from : doped`), so it
has no structure files for them. It needs a Materials Project API key in `CaO_screen.parameters`.

A smaller example, CaO doped with Sb on Cirrus, is built into `dwf.py`. The command
`python3 dwf.py --example CaO_Sb` writes it as `CaO_Sb.parameters` and `CaO_Sb.run`.

### Running a project

Let `DWF` be the folder that holds `dwf.py`. From the project's folder:

```bash
python3 $DWF/dwf.py CaO_screen --prepare-only
```

```bash
nohup python3 $DWF/dwf.py CaO_screen > run.log 2>&1 &
```

```bash
python3 $DWF/dwf.py CaO_screen --status
```

The first command writes the inputs of the first jobs and submits nothing, so that you can check
them. The second starts the run. The run goes through every step from A1 to F2 and waits for its
jobs, which can take days, so start it with `nohup` (or inside `tmux` or `screen`) so that it keeps
going after you log out. The third command lists which steps have finished.

If the run stops for any reason, start it again with the same command. It carries on from where it
stopped and does not repeat finished work.

The results are collected in one file, `dwf_CaO_screen/results.dwf`, in the way a `.castep` file
collects a CASTEP run. It lists every step and its status, the settings you gave, and each phase's
results. The workflow rewrites it each time a step finishes. Each phase's folder also has a
`summary.txt` with that phase's results alone. For example, `E_thermo/summary.txt` has the
formation energies, transition levels and Fermi levels.

**On a first run, stop after phase B** (`--until B`) and read `B_candidates/summary.txt` before
the screening starts. It shows the list of candidates, and which screening cell B3 chose and why.
Phase C's cost is set by these two things. Each candidate costs about one CASTEP relaxation per
charge state in C2, and the cost of each relaxation grows roughly as the cube of the screening
cell's number of atoms.

### Before you run

Check these before the first run:

- the budget code (`--account`) and the CASTEP module in the CASTEP job template;
- the budget code and Python environment in the MACE and model job templates, and the GPU
  partition and QoS in the GPU template, against your machine's documentation;
- the cores and walltimes in `NAME.run`, which are only starting points;
- the pseudopotentials: `CaO_prim.cell` has no `species_pot` block, so CASTEP uses its default
  on-the-fly potentials for every element;
- the cut-off in the dielectric calculation's `.param`;
- the competing phases, if you list them yourself: include every phase that could limit a dopant.

### Starting your own project

`python3 dwf.py --example NAME` writes `NAME.parameters` and `NAME.run`, with a comment on every
setting, for you to edit. It stops rather than overwrite a file that is already there.

A project made for an older `dwf.py` may be a single file, `NAME.dwf`. The command
`python3 dwf.py --split NAME.dwf` splits it into the two files. A work directory made by an older
`dwf.py` can be brought up to date with `--migrate`
([Older work directories](#older-work-directories)).

---

## How a run behaves

### Steps run in order, and finished steps are remembered

The steps run in the order of the table above, because each step uses the results of the steps
before it. When a step finishes, the workflow records it in `state.json` in the work directory,
together with a fingerprint of everything the step used: its settings, the files it read, and the
results of the earlier steps it needs. The next time you run `dwf.py`, a finished step whose
fingerprint has not changed is skipped.

### Stopping and carrying on

You can stop a run at any time. Press Ctrl-C, or create a file called `STOP` in the work directory
(`touch dwf_NAME/STOP`), which stops the run at its next check of the queue. A crash, or losing your
login session without `nohup`, stops it too.

To carry on, run the same command again. Finished steps are skipped. A step that was part-way
through carries on where it was: jobs that were submitted keep running in the queue, and jobs that
have finished are picked up rather than run again.

### Changing a setting

If you change a setting in `NAME.parameters`, the steps that use it run again the next time you
start `dwf.py`. The steps after them run again only if their inputs change as a result. A CASTEP job
whose own inputs are the same as before is reused, not repeated. For example, raising `hull_margin`
makes C3 run again; C3 then keeps more candidates, and only the jobs of the extra survivors are
submitted.

A finished CASTEP job whose inputs would now be different is a problem, because its results were
made with the old settings. The workflow stops rather than mix results from two sets of settings.
You then have two choices. `--redo STEP` starts that step again from scratch; its old job folders
are kept, renamed `<name>.old-<time>`. `--force` keeps the old results as they are.

### Changing how jobs run while the run is going

The workflow reads `NAME.run` again whenever the file changes, at its next check of the queue. The
step that is running then uses the new values of these settings: `max_jobs`, `array`, `array_min`,
`max_walltime`, `walltime`, `walltime_safety`, `max_restarts` and `poll`. The log says which
changed. The steps after it use the new values too. Any other change to `NAME.run`, and any change
to `NAME.parameters`, needs the run to be restarted.

Lowering `max_jobs` cancels the newest of the step's jobs that have not started yet. They go back
into the workflow's own queue and are sent again as places free up. Jobs that are already running
are left to finish. So to go from 200 queued jobs to 50, change that one line and wait for the
next check of the queue.

If the edited file cannot be read, for example because of a typo, the workflow warns you and keeps
the old settings until the file changes again.

### Cancelling jobs yourself

You can cancel CASTEP jobs with Slurm's `scancel`, even all of them at once with
`scancel -u $USER`, and the workflow does not treat this as a failure. A job that had not started
goes back into the workflow's queue as it was. A job that was running carries on later from its
checkpoint, or from its last geometry step, in the same way as after a time limit. This does not
use up one of its restarts (`max_restarts`).

While `dwf.py` is running, it will send cancelled jobs again as soon as `max_jobs` allows. To stop
everything, create the `STOP` file first and cancel the jobs afterwards. The next run sends them
again. This only works with Slurm: with other schedulers a cancelled job still counts as failed.

---

## How the jobs run

The workflow runs three kinds of job: CASTEP calculations, MACE relaxations and, in F2, model
trainings and phonon calculations. Each kind is handled differently.

### CASTEP jobs

Every CASTEP calculation goes through the job runner described in `README_runner.md`. For each
calculation the runner does these things in turn:

1. It runs a CASTEP dry run, which tells it how many k-points the calculation has and how much
   memory it needs.
2. It plans the job: how many nodes or cores, which partition, and how much walltime.
3. It writes the job script from your template and submits it.
4. It waits for the job, and reads the result when it finishes.
5. If a relaxation runs out of time, it submits a new job that carries on from where the old one
   stopped.

The runner never has more than `max_jobs` of a step's jobs queued or running at once. A restart
waits for a free place like any other job. Without that rule, a batch of packed jobs that all ran
out of time together could flood the queue, because each calculation in a pack restarts as a job
of its own.

### MACE jobs

Three steps relax structures with MACE: B2, C1 and C4. B2 is by far the biggest, because it relaxes
every candidate in every supercell size, which can mean tens of thousands of relaxations.

**Without a MACE job template**, the relaxations run one after another on the machine where
`dwf.py` runs. That is only practical on a workstation, or for a small project.

**With a MACE job template** (`mace_jobscript`), the relaxations run as Slurm jobs on compute
nodes. Each job runs several worker processes side by side on one node. The number of workers is
`mace_pack`, which by default fills the node with workers of `mace_threads` threads each: 36 workers
on a 288-core Cirrus node, or 16 on a 128-core ARCHER2 node. A step has at most `mace_max_jobs` of
these jobs in the queue at once.

The relaxations are shared out between the jobs, biggest first. Within one job, all the workers
take relaxations from the same list, `tasks.json`. Each worker takes the next relaxation that no
other worker has taken yet, marking it with a claim file, and carries on until none are left. This
keeps every worker busy to the end. An earlier version gave each worker a fixed share beforehand,
and then the whole node waited for the slowest share, because nobody can know in advance how many
steps a relaxation will take.

Each result is saved in its own file the moment it is finished. So a job that runs out of time
loses only the relaxations it had not finished. Those go into the next round of jobs, packed into as
few jobs as possible. A round of jobs that all reach their time limit together therefore becomes a
new round of about the same number of jobs, not hundreds of small ones.

If jobs keep ending without finishing their relaxations, the workflow stops. A relaxation that a
worker had started but not finished counts as one failed attempt. A job that started nothing at all,
for example because it could not find its Python, counts an attempt for every relaxation it held.
After three attempts the run stops and says how the last job ended: either Slurm's time-limit
message, or the last line of a worker's log, such as a Python error. Once you have fixed the cause,
`--resubmit-failed` gives those relaxations three more attempts.

You can follow a MACE job while it runs. Its `progress.txt` starts with a count, such as
`200/398 relaxations done, the last at 14:02:11`, followed by one line per finished relaxation, so
`tail -f progress.txt` follows it. Every ten minutes the workflow's log gives the step's total, for
example `B2: 5,231/19,920 MACE relaxations done (26%); 50 jobs queued or running`.

A few more details:

- The workflow reads the whole queue with one `squeue` call per check, however many jobs it has.
- A foundation model is downloaded on the machine where `dwf.py` runs, and copied into
  `<workdir>/mace_models/`, where the compute nodes can read it.
- `--no-wait`, `--prepare-only` and the `STOP` file work for MACE jobs as they do for CASTEP jobs.
- Each of the three steps can have its own job settings, in `%block runner_scan` (B2),
  `%block runner_prerelax` (C1) and `%block runner_distort` (C4) in `NAME.run`. A big screen
  usually gives B2 more jobs (`mace_max_jobs`) and a longer time limit (`max_walltime`) than the
  other two.

### Model jobs (F2)

F2 trains a machine-learned model of each defect and then uses it to calculate phonons. Each
training runs `mace_run_train` (the command is `model_command`) in the model's folder. Each phonon
calculation runs `python3 dwf.py --phonon-worker spec.json` in its own folder.

With a model job template (`model_jobscript`), each training and each phonon calculation is a Slurm
job, which the workflow waits for as it waits for CASTEP jobs. Without the template, they run one
after another on the machine where `dwf.py` runs.

If a training ends without producing a model, or a phonon job ends without its result, the run
stops and shows the end of the job's log. A phonon job saves its progress every five minutes, so
after a time limit `--resubmit-failed` carries it on from where it stopped. If a model's training
data or settings change, its old model is deleted and it is trained again.

### Cores, nodes and walltimes for each step

The runner settings at the top of `NAME.run` (cores or nodes, walltime, partitions and so on) apply
to every CASTEP step. Some steps need different settings. A1's single points of a two-atom cell
need a few cores for a few minutes, while D1's production relaxations need whole nodes for a day.
A *runner block* in `NAME.run` changes the settings for some steps only, and changes only the
keywords it gives. For example, on Cirrus:

```
max_cores : 64                 # every step, unless a block says otherwise
%block runner_converge         # A1
max_cores    : 16
max_walltime : 0:20:00
%endblock runner_converge
%block runner_production       # C10, D1, D2, F1 and F2
max_cores    : 288
max_walltime : 24:00:00
%endblock runner_production
```

On a machine that charges for whole nodes, such as ARCHER2, the blocks give `max_nodes` instead of
`max_cores`.

Three blocks cover a group of steps each. The others cover one step each.

| Block | Steps it applies to |
|---|---|
| `runner_host` | Every CASTEP step of phase A, and the competing phases wherever they run. These are all small bulk cells: A1, A2.1, A2.2, A2.3, A3.1 and E1.1. |
| `runner_screen` | Every CASTEP step at the screening settings: C2, C3's single points, C5, C6, C7 and C9. |
| `runner_production` | Every CASTEP step at the production settings: C10, D1, D2, F1 and F2's single points. |
| `runner_converge` | A1 |
| `runner_relax` | A2.1 |
| `runner_bands` | A2.2 |
| `runner_dielectric` | A2.3 |
| `runner_ref_phases` | A3.1 |
| `runner_phases` | E1.1 |
| `runner_filter` | C3 |
| `runner_drelax` | C5 |
| `runner_rank` | C6 |
| `runner_spread` | C7, in every size it measures in |
| `runner_excite` | C9, all three of its batches |
| `runner_validate` | C10 |
| `runner_relaxations` | D1 |
| `runner_zpl` | D2, all three of its batches |
| `runner_ccd` | F1 |
| `runner_lineshape` | F2 |

You only need blocks for the steps you want to change. A step starts from the settings at the top of
`NAME.run`. Its group's block is applied on top of those, and then its own block. When two give the
same keyword, the later one wins. C2 has no block of its own, because its name is also its group's
name: set C2 with `runner_screen`, and give the other screening steps their own blocks where they
should differ.

The screening steps (C2, C3, C5, C6, C7 and C9) default to `max_restarts : 0` and
`tolerate_failures : true`. A screening job that fails is marked as failed and the others carry on,
rather than the failed job being rescued. The production steps (C10, D1, D2, F1 and F2) default to
`tolerate_failures : true`. A runner block can change either default.

A runner block can also hold its own `%block partitions`, which replaces the whole partition list
for those steps. For example, you could send A1's jobs to a short-job QoS.

Runner settings never change results, so changing them never makes a step run again. When you next
start `dwf.py`, the jobs it has not yet submitted use the new settings, and so do the restarts of
jobs that are already queued.

The MACE and model jobs have their own settings (see [MACE](#mace) in the settings reference). They
share only `submit_cmd`, `status_cmd`, `poll` and `cores_per_node` with the CASTEP jobs.

### Machines that charge by the core (Cirrus)

Some machines, such as Cirrus, share each node between several jobs and charge only for the cores a
job asks for. On such a machine a job should ask for exactly what it needs. Set
`cores_per_node : 288` and `charging : core`. The runner then plans each job like this:

1. It chooses the number of MPI processes, up to `max_cores`. It parallelises over k-points first,
   running all the k-points side by side when there are no more of them than `max_cores`, and uses
   the remaining processes for G-vector parallelism.
2. On Cirrus a job's memory comes with its cores: 2.66 GB per core on the `standard` partition and
   5.33 GB on `highmem`. Cirrus does not accept a `--mem` request. So the runner puts the job on the
   first partition where one core's memory is enough for one process, and asks for just those
   cores on one node.
3. If no partition gives one process enough memory per core, each process gets as many cores as its
   memory needs (`--cpus-per-task`). The runner chooses the partition where that takes the fewest
   cores in total. With `omp_threads : auto`, the extra cores run OpenMP threads.
4. A job with more processes than one node has cores takes whole nodes, with `--exclusive`. Cirrus
   requires this, and charges for the whole nodes. The job uses up to `max_nodes` nodes (by default,
   as many as `max_cores` needs) and all of their cores.

The log shows what each job asks for, for example
`64 processes x 2 cores (128 cores of a shared node, standard)`. The job template needs the
placeholders `{NODES}`, `{TASKS_PER_NODE}` and `{CPUS_PER_TASK}`, as in `cirrus.sh`.

### Several jobs in one Slurm job (`pack`)

Every job waits in the queue on its own, and on a busy machine the waiting can take longer than the
job. With `pack : N` in a step's block, up to N of the step's jobs go into one Slurm job, which waits
in the queue once. How the jobs share the Slurm job depends on how the machine charges.

**On a machine that charges by the core (Cirrus)**, the pack asks for the cores of all its jobs
together, on one node, as long as they fit on the node and use the same partition. For example,
eight of A1's 16-core single points can share one 128-core job. Each job keeps its own plan and
runs with its own `srun --exact`. It asks for its share of the pack's memory with
`--mem-per-cpu`, using the value Slurm sets in the job (`SLURM_MEM_PER_CPU`).

**On a machine that charges for whole nodes (ARCHER2)**, a node is charged in full however few cores
a job uses. There `pack : N` runs N jobs side by side on one node, each on 1/N of its cores. With
`pack : 4` on ARCHER2, that is four jobs of 32 cores each. This suits steps with many small jobs,
such as A1:

```
%block runner_converge
max_nodes    : 1
max_walltime : 0:20:00
pack         : 4
%endblock runner_converge
```

In both cases:

- Each job is planned for its own share of the node, as usual. On a whole-node machine the jobs get
  three-quarters of the node's memory between them, in proportion to their cores, and the rest is
  left for the system. A job too big for its share runs on its own.
- When fewer than N jobs are left, the last packs share them out evenly, so each job gets more of
  the node. A job left on its own gets whole nodes.
- The pack asks for the longest walltime of its jobs. It keeps all its cores until its last job
  ends, and you are charged for them, so pack jobs that take about as long as each other: dry runs,
  A1's single points, or a step's screening runs, rather than relaxations of very different sizes.
- A job that has to be restarted, such as a relaxation that ran out of time, runs on its own. A job
  that fails does not stop the others in its pack.
- The pack's job script is `jobs/<step>/packs/pack_NNN/job.sh`. Each job still has its own folder,
  where it writes its output and its `slurm-<job id>.out`.
- Packing needs `cores_per_node`, and a job template whose CASTEP line uses `srun`, because each job
  in the pack is started with its own `srun --exact`.

### Job arrays (`array`)

A step of thousands of jobs, such as C2 in a big screen, would need thousands of `sbatch` calls.
With `array : N`, Slurm receives the jobs as job arrays of up to N tasks instead. Jobs that are
planned alike go into one array. With `pack` as well, each task of an array is a pack: one node
running several jobs side by side. With `pack` equal to the cores per node (40 on young-ng, 128 on
ARCHER2), each job has one core. For example:

```
%block runner_screen           # C2, C3, C5, C6, C7, C9: the screening jobs
max_nodes : 1
pack      : 4                  # four jobs side by side on a node
array     : 500                # the packs go as job arrays of up to 500 tasks, one node each
max_jobs  : 500                # at most 500 tasks (nodes) queued at once: 2,000 jobs
%endblock runner_screen
```

- Jobs planned alike (the same processes, cores per process, memory and partition) go N to a task,
  in one array. A job too big to share a node goes in a plain array with the jobs planned like it.
- Every task is a full pack. The jobs left over, fewer than N, go as a pack of their own, with each
  job given more of the node.
- `max_jobs` and `array_min` count tasks, and each task is a node of N jobs.
- The array's job script is `jobs/<step>/packs/pack_array_NNN/job.sh`, and the list of its jobs is
  `tasks.txt` beside it. Each job's output, `slurm-<array job id>_<task>.out`, is in the job's own
  folder.
- With one core per job, each job has only a small share of a node's memory (3.4 GB on young-ng),
  and takes up to N times as long as it would on N cores. This suits small cells, and you need to
  keep `max_walltime` in mind.

Sites limit the size of an array. Slurm's default allows 1,000 tasks, and
`scontrol show config | grep -i maxarray` shows your site's limit.

### Dry runs

Before planning a job, the runner runs CASTEP once with `--dryrun`. This takes a few seconds and
tells the runner how many k-points the job has and how much memory it will need. By default each
dry run is a small job of its own (`dryrun_on : compute`), which waits in the queue like any other
job and, on ARCHER2's `standard` partition, takes a whole node.

There are two ways to make dry runs cheaper:

- **On the login node.** With `dryrun_on : login`, the dry runs run where `dwf.py` runs, with the
  command in `dryrun_cmd`, and never go to the queue. Where a serial CASTEP runs on the login nodes
  (`castep.serial` on ARCHER2), this is the quickest way.
- **Many in one job.** With `dryrun_on : compute` and `dryrun_pack : N`, up to N of a step's dry runs
  run side by side in one job, one process each with `dryrun_mem_gb` of memory. The job script is
  `jobs/<step>/packs/dryrun_NNN/job.sh`.

N can be more than a node holds at once. The job then runs as many dry runs side by side as the
node's cores and memory allow, and each core works through its share of the rest one after
another. Jobs that would give the same dry run share one: the same cell, species, starting spins and
`.param` (atom positions don't matter, because the defect cells have no symmetry). In C2 that means
one dry run for each composition group, charge state and starting spin. Screening the CaO
project's 4,709 candidates (511 composition groups) in three charge states each would mean 14,127
relaxations but only about 1,500 dry runs. These settings fit them into four jobs on young-ng:

```
dryrun_pack : 400              # up to 400 dry runs to a job: 40 at a time, 10 in turn on each core
dryrun_time : 1:00:00          # long enough for each core's dry runs, one after another
```

A dry run usually takes well under a minute, but give `dryrun_time` room to spare. Dry runs that a
job had no time for stop the step, and `--resubmit-failed` then sends each as a job of its own.

---

## The command line

```
python3 dwf.py NAME [STEP ...] [--until STEP] [--redo STEP] [--status] [--prepare-only]
                    [--no-wait] [--resubmit-failed] [--force] [--migrate]
python3 dwf.py --example [NAME]
python3 dwf.py --split OLD.dwf
```

`NAME` is the project. You can write it as `CaO_Sb`, `CaO_Sb.parameters` or `CaO_Sb.run`; either
way `dwf.py` reads both files.

| Option | What it does |
|---|---|
| `STEP ...` | Runs only these steps. A step can be given by its name (`relax`), its label (`A2.1`) or its phase letter (`C`). Without this, every step runs. |
| `--until STEP` | Stops after this step or phase, for example `--until B`. |
| `--redo STEP` | Starts this step again from scratch. Its old job folders are kept, renamed. You can give it more than once. |
| `--status` | Lists every step with its status: when it finished and its one-line result, `running`, or not run yet. It also rewrites `results.dwf`. Nothing runs. |
| `--prepare-only` | Writes the inputs and dry runs of the next CASTEP jobs, and submits nothing. |
| `--no-wait` | Submits what is needed and exits. Run the same command later to carry on. |
| `--resubmit-failed` | Starts failed CASTEP jobs again, and gives MACE relaxations whose jobs gave up three more attempts. |
| `--force` | Keeps the results of jobs whose inputs have changed, instead of stopping. |
| `--migrate` | Brings a work directory made by an older `dwf.py` up to date ([Older work directories](#older-work-directories)). |
| `--example [NAME]` | Writes the annotated example project, `NAME.parameters` and `NAME.run`. The default name is `example`. It stops rather than overwrite an existing file. |
| `--split OLD.dwf` | Splits an older single-file project into `OLD.parameters` and `OLD.run`, keeping its comments. It leaves out settings of steps that no longer exist, and lists them at the top of each file. It stops rather than overwrite an existing file. |
| `--conv NAME` | Runs the job runner on its own, for the supercell-size series of one defect described in `NAME.conv` (see `README_runner.md`). |
| `--conv-example` | Prints an annotated `.conv` file with every runner keyword. |
| `--batch FILE` | Runs the job runner on its own, for the CASTEP calculations listed in a batch file (see `README_runner.md`). |

Two more options exist for the jobs themselves: `--mace-worker` is what a MACE job runs, and
`--phonon-worker` is what an F2 phonon job runs. You never need them yourself.

Some examples:

```bash
python3 dwf.py CaO_Sb B1            # only the candidate list, which is quick, to check it
python3 dwf.py CaO_Sb --until B     # phases A and B, then stop
python3 dwf.py CaO_Sb E             # phase E again, for example after changing gap
python3 dwf.py CaO_Sb --redo filter # C3 from scratch, then whatever its new results change
```

---

## What the workflow writes

### The input files you give it

| File | Named by | Used for |
|---|---|---|
| `NAME.parameters` | the command line | The science: every setting except how the jobs run. |
| `NAME.run` | the command line | How the CASTEP, MACE and model jobs run. |
| The production `.param` | `param` | The CASTEP settings every job starts from ([details](#the-production-param)). |
| The host `.cell` | `host_cell` | The host structure, and settings such as `species_pot` that every job copies ([details](#the-host-cell)). |
| The dielectric `.param` and `.cell` | `dielectric_param`, `dielectric_cell` | The DFPT calculation of A2.3. Optional ([details](#the-dielectric-param-and-cell)). |
| Competing-phase structures | `%block phases` | The reference energies of A3.1 and E1.1. Optional ([details](#competing-phase-structure-files)). |
| The CASTEP job template | `jobscript` | Every CASTEP job ([details](#the-castep-job-template)). |
| The MACE job template | `mace_jobscript` | The MACE jobs of B2, C1 and C4. Optional ([details](#the-mace-job-template)). |
| The model job template | `model_jobscript` | F2's trainings and phonon calculations. Optional ([details](#the-model-job-template)). |

File names are relative to the folder that holds the project's two files.

### The work directory

Everything the workflow writes goes into one work directory, `dwf_<name>/`, beside the project's
files. The setting `workdir` changes its name.

```
dwf_CaO_Sb/
  results.dwf        the whole run in one file (see below)
  state.json         which steps have finished, and with what inputs
  STOP               create this file to stop a running dwf.py
  A_host/            phase A: production.param (your .param with the converged cut-off),
                     host_relaxed.cell (the relaxed host), the competing phases doped
                     chose (phases_doped.json) and the Materials Project's replies
                     (materials_project/), and the jobs of A1 to A3.1
  B_candidates/      phase B: ladder.json (the supercell sizes), mace/ (one file for every
                     MACE relaxation of B2 and C1), and jobs/mace_scan/ (B2's MACE jobs)
  C_screen/          phase C: mace/ (C4's MACE relaxations), structures/ (the structures of
                     every step), and jobs/ (the CASTEP jobs of every step, and the MACE
                     jobs of C1 and C4)
  D_production/      phase D: structures/ (D1's relaxed ground states and D2's relaxed
                     excited states) and jobs/
  E_thermo/          phase E: formation.png (the formation-energy plot) and jobs/phases (E1.1)
  F_lineshape/       phase F: ccd/ (F1's diagrams and lineshapes), lineshape/ (F2's),
                     model/ and phonons/ (F2's models and phonon calculations), and jobs/
  mace_models/       the MACE foundation model, where the compute nodes can read it
```

**`results.dwf` is the file to read.** Like a `.castep` file, it holds the whole run in one place.
It starts with every step and its status, in the same form as `--status` prints it. Then come the
keywords your project's files give, as you wrote them. Then come the results of each phase that has
run, A to F, with every step's tables. The workflow rewrites it whenever a step finishes or stops,
at the end of every run, and when you use `--status`. No step reads it, so editing it changes
nothing.

Every phase folder has the same layout:

- **`results.json`** holds everything the later steps need from this phase, under the name of the
  step that worked it out. A step reads only the `results.json` files of earlier phases, and the
  files they name, such as the relaxed host and the structures.
- **`summary.txt`** holds the same results for you to read. For each step it gives when the step
  finished, its one-line result, and its tables: the convergence test, the candidates, the filter's
  verdicts, the rankings, the formation energies and so on. No step reads it.
- **`structures/`** holds the structures the phase made, as CASTEP `.cell` files. You can look at
  one with `ase gui`, or convert it to another format, such as `.cif`, with `ase convert`.
- **`jobs/<step>/<job>/`** holds one CASTEP calculation each: its `.cell`, `.param` and `.castep`,
  its relaxed structure (`-out.cell`), its checkpoint (`.check`, unless it was deleted), its job
  scripts (`job.sh` and `dryrun.sh`) and `job_info.json`, which records what the runner decided and
  how each job went.

Each `jobs/<step>/` folder also has a `batch_results.json`, and a `progress.txt` that counts the
step's finished calculations as they finish. Its first line is the count, for example
`1,201/4,980 calculations done (3 failed), the last at 14:02:11`, and below it is one line for each
calculation as it finishes. So `tail -f C_screen/jobs/screen/progress.txt` follows C2. With `pack`
or `dryrun_pack`, the folder also has a `packs/` folder with each pack's job script.

### What each phase passes on

Each phase's `results.json` holds these results, which the later phases use:

| Phase | What its `results.json` holds | Used by |
|---|---|---|
| A | The converged cut-off and k-point spacing and `production.param`. The relaxed host cell and its energy per atom. The VBM, CBM, gap and the `.bands` file. The dielectric constants ε₀ and ε∞. The energies of the host and pure elements at the screening settings, and the chemical potentials at each limit at those settings. | every later phase |
| B | Each candidate: its id, components, composition group, orientations and sites. The ladder of supercell sizes. Each candidate's MACE relaxation energy in every size, and the size where it converged. The screening cell, what set its size, the band edges' effective masses, and how many of each band edge's valleys the cell folds onto Γ. | phases C to F |
| C | Each candidate's starting structure and where its defect is. Every screening run's energy, final spin, gap levels and structure, and the host's band edges at Γ. The survivors of C3 and the charge states each carries on. C4's lowest MACE minima and C5's relaxations of them. The ranked structures of C6. C7's measured spread of each survivor's defect levels, and C8's electronic cell. C9's ground states, defect levels and excitations, with their verdicts. C10's finite-size test. | phases D and E (C10's results are for you only) |
| D | Every production relaxation: its energy, final spin, status and structure. The electronic cell's pristine energy and band edges. Each excitation's ZPL, vertical absorption energy, ΔQ, one-dimensional Huang–Rhys and Debye–Waller estimates, and verdict. | phases E and F |
| E | The competing phases' energies at the production settings. The chemical potentials at each limit. The charge correction of each defect and charge state. Formation energies, transition levels, and the Fermi level of each set of dopants. The excitations chosen for phase F. | phase F |
| F | Each excitation's one-dimensional configuration-coordinate diagram, and F2's multi-mode lineshape. | you only |

### Job names

Each job's name says what it is. Using candidate `d001` as an example:

| Job name | What it is | Step |
|---|---|---|
| `d001_qm1_s2` | d001 in charge state −1, starting with a spin of 2 (two unpaired electrons, a triplet). `qp1` means +1 and `q0` neutral. | C2 |
| `d001_q0_bw` | A single point of d001's relaxed neutral state that writes the band weights. C2 uses it with `screen_levelless : neutral`. | C2 |
| `d001_qm1_bw` | A single point of d001's screened −1 structure that writes the band weights, for C3's band-state test. | C3 |
| `d001_qm1_bm0.40` | d001 in −1 with the bonds around the defect made 40 % shorter, relaxed with MACE. | C4 |
| `d001_qm1_m1` | The lowest distinct minimum of all d001's MACE relaxations, relaxed with CASTEP in charge state −1. | C5 |
| `..._to_q0` | A structure found in another charge state, tried in the neutral state. | C6 |
| `spread/n320/d001_qm1` | C7's k-point single point of d001's lowest −1 structure in the 320-atom cell. `spread/n320/host` is the pristine cell's. | C7 |
| `d001_qm1_k0` | C6's lowest −1 structure relaxed again in the electronic cell. | C9 |
| `d001_qm1_gs`, `d001_qm1_ex2` | Its ground state with the band weights, and its excitation in spin channel 2. | C9, D2 |
| `d001_qm1_gs_G` | The Γ-only ground state that D2 falls back to. | D2 |
| `d001_qm1` | Its production relaxation. | D1 |
| `d001_qm1_n216` | A relaxation in the 216-atom size. | C10 |
| `d001_qm1_ex2_p03_g`, `..._p03_e` | The ground-state and excited-state single points at the fourth point of F1's path. | F1 |
| `d001_qm1_d001` | A single point of a randomly displaced copy. | F2 |

A supercell size is tagged with `n` and its number of atoms, so `n320` is the 320-atom cell.

---

## Older work directories

The workflow has been reorganised a few times. `dwf.py` recognises the older layouts and tells you
what to do.

**Projects with a single `NAME.dwf` file, and the old phase D.** In earlier versions a project was
one file, and phase D held the ground and excited states. `python3 dwf.py --split NAME.dwf` writes
the two project files. `dwf.py` stops on a work directory with the old layout. Once none of its jobs
from the old D6 onwards are queued or running, `python3 dwf.py NAME --migrate` moves everything to
the current layout:

- C6's, C9's and C10's jobs, structures and results move from `D_states/` to `C_screen/`;
- `E_production/` becomes `D_production/`, `F_thermo/` becomes `E_thermo/`, and `G_lineshape/`
  becomes `F_lineshape/`;
- the paths in every `results.json` and in `state.json` are changed to match, the old D1 to D5 are
  removed from `state.json`, and every `summary.txt` is written again.

`D_states/` keeps what the old D1 to D5 made, which nothing reads any more. If a step from the old
D6 onwards is still recorded as running, `--migrate` refuses: let it finish with the older
`dwf.py` first.

**The competing phases at the production settings** used to be A3.1 and A3.2 and are now E1.1 and
E1.2. On a work directory from that time, any run of `dwf.py` moves their jobs from
`A_host/jobs/phases/` to `E_thermo/jobs/phases/`, where E1.1 reuses the ones it still needs. If
that old A3.1 was still running, its record is dropped with a warning; cancel any of its jobs still
in the queue.

After a migration, the steps added since then (A3.1 and A3.2), C3 and so C4 to C6, and E1.1 and
E1.2 run again. The steps after C6 run again only where their inputs change.

**A work directory with the old C4 `dopant_phases` step** needs no `--migrate`. That step's record is
dropped, its jobs stay unused in `C_screen/jobs/dopant_phases/`, and C3 onwards runs again.

---

## The phases step by step

This section describes what each step does, why it is there, and what it decides. The settings
that control each step are listed in the [Settings reference](#settings-reference), grouped by
phase in the same way.

### Phase A: the host

Phase A makes the reference calculations that every later phase depends on: converged CASTEP
settings, the relaxed host crystal, its band edges, its dielectric constant, and the energies of
the elements.

Every job the workflow runs copies the `species_pot` block from the host `.cell` file, along with
any other setting in that file apart from the structure and k-points. So list the dopants'
pseudopotentials there too, or leave the block out to use CASTEP's default on-the-fly potentials
for every element.

| Label | Step | What it does | It stops if |
|---|---|---|---|
| A1 | `converge` | Converges the k-point grid, then the cut-off, with single points of the primitive cell. | a single point has no converged energy, or only the finest value is within tolerance |
| A2.1 | `relax` | Relaxes the host's lattice and atoms. | the relaxation doesn't finish |
| A2.2 | `bands` | Finds the VBM, CBM and gap on a dense k-point grid. | there is no `.bands` file |
| A2.3 | `dielectric` | Calculates the static dielectric constant with DFPT, unless you give it. | the output has no static permittivity |
| A3.1 | `ref_phases` | Calculates the host's and the pure elements' energies at the screening settings. | a calculation doesn't finish |
| A3.2 | `ref_limits` | Works out the chemical-potential limits at the screening settings. | a pure element of the host is missing |

#### A1: converging the k-points and the cut-off

A1 makes two scans, one after the other.

The first scan converges the k-point grid. It runs single points of the primitive cell on
Monkhorst–Pack grids from `converge_kgrid_min` to `converge_kgrid_max`, in steps of
`converge_kgrid_step`. One number each gives n × n × n grids, for example 4, 6, ..., 14. Three
numbers each give a non-cubic grid, for example `4 4 2` to `12 12 6` in steps of `2 2 1`. These
single points use a cheap cut-off, `converge_kcutoff`, because the k-point convergence barely
depends on the cut-off. Their jobs are in `A_host/jobs/converge/kpoints/`.

The second scan converges the cut-off. It runs a single point at every value in `converge_cutoffs`,
on the converged grid. Its jobs are in `A_host/jobs/converge/cutoff/`.

Each scan takes the coarsest grid, or the lowest cut-off, whose energy per atom is within
`converge_tol` of the finest value's, provided every finer value is within it too. If only the
finest value passes, the step stops and asks for a higher `converge_kgrid_max` or more cut-offs. The
single points that have finished are reused when you run again.

Every later cell gets its k-points from a spacing rather than a grid, because the cells differ in
size and shape. A1 therefore turns the converged grid into a spacing: the spacing halfway between
that grid and the next coarser one, along the reciprocal-lattice direction that needs the finest
spacing. This choice gives the host the same grid even after A2.1 changes its lattice slightly, and
gives an m × m × m supercell the converged grid divided by m. `summary.txt` shows both the grid and
the spacing.

A1 writes `A_host/production.param`. It is your `.param` with the converged `cut_off_energy`, and
without any `charge` or `spin`, because every job sets its own. Every later job starts from this
file.

If you give `kspacing`, the k-point scan is skipped and only the cut-off is converged. With
`converge : false`, A1 runs nothing: your `.param` is used as it is, and the k-point spacing is
`kspacing`, or else the spacing of the grid in the host `.cell`.

#### A2.1: relaxing the host

A2.1 relaxes the lattice and the atoms of the host, with symmetry, at the production settings. The
relaxed cell, `host_relaxed.cell`, is the cell every later phase builds its supercells from, and its
energy per atom is recorded as `e_bulk`.

#### A2.2: the band edges

A2.2 runs a single point of the relaxed host on a Γ-centred grid with the spacing
`bands_kspacing`, by default half the production spacing. The VBM and CBM are the highest occupied
and the lowest empty eigenvalues over that grid, and the gap is their difference. E3 uses this
calculation's `.bands` file again for the free electrons and holes.

The band edges are found on a uniform grid, not along a band-structure path. If the band edges may
lie between grid points, make `bands_kspacing` smaller, or give the gap yourself with `gap`.

#### A2.3: the dielectric constant

The corrections for charged defects need the static dielectric constant, which includes both the
electronic and the ionic response. If you give it with `dielectric`, nothing runs. Otherwise A2.3
runs one density-functional perturbation theory (DFPT) calculation on the relaxed host
(`dielectric_task`, by default `phonon+efield`, at q = Γ). The static constant ε₀ is the average of
the diagonal of the DC permittivity that CASTEP prints, and the step warns you if the diagonal
elements differ by more than 10 %.

CASTEP's DFPT needs norm-conserving pseudopotentials, fixed occupancies and no spin polarisation.
The production settings usually have none of these, so give the calculation its own files:
`dielectric_cell`, a `.cell` whose `species_pot` names norm-conserving potentials, and
`dielectric_param`, a `.param` with a cut-off suited to them. Without these files, A2.3 uses the
production settings with `fix_occupancy : true` and `spin_polarized : false`, and warns you if the
potentials don't look norm-conserving.

#### The competing phases

A defect's formation energy depends on the chemical potential of each element it adds or removes.
The chemical potentials are limited by the other phases those elements can form: the *competing
phases*. The workflow calculates these phases in two places, and each place runs only the phases it
needs.

- **A3.1** runs, at the cheap screening settings, the host and the pure elements of the host and of
  each dopant. These are the constituents of the defects, and C3 needs them.
- **E1.1** runs, at the production settings, the compounds as well: the host's own compounds (CaO₂
  for CaO) and the compounds of the dopants that reach phase D. E3's formation energies need them.

The split saves a great deal of work. With doped, a screen of CaO with 33 dopants had 287 competing
phases, most of them compounds of dopants whose defects never reach phase D.

The phases can come from three places:

- **Your own structure files**, listed in `%block phases`, one phase per line, with options such as
  `molecule`, `metal` or `kspacing=` ([details](#competing-phase-structure-files)).
- **The Materials Project, through doped** (`phases_from : doped`).
- **Neither.** Then there are no limits: C3 compares defects only within their composition groups,
  and E3 leaves the chemical-potential terms out of the formation energies.

You can also give the production limits yourself in `%block chemical_potentials`. E1.1 then runs
nothing, and E1.2 uses your values. Those values are on the energy scale of the production runs,
which the screening runs don't share, so A3.1 still runs the phases of `%block phases` or doped if
you give them.

In E1.1 the solids relax their lattice and atoms. In A3.1 they are single points unless `ref_relax`
says otherwise. Molecules relax their atoms in a fixed box at the Γ point.

**How doped's phases are run.** doped's phases are the Materials Project's structures, and the
workflow runs them the way those structures are best run:

- Each solid runs as its primitive cell, made exactly symmetric with pymatgen, so that CASTEP finds
  every symmetry operation.
- Magnetic moments below 0.1 μB in the Materials Project's own results are noise, and are removed.
  A moment of −0.001 μB on one atom of non-magnetic Na once made CASTEP treat that atom as a
  different species and keep only 6 of its 24 symmetry operations.
- A phase with no moment left runs without spin polarisation, which halves its cost. O₂ keeps its
  triplet.
- doped puts its molecules (H₂, N₂, O₂, F₂ and Cl₂) in 30 Å boxes. The workflow moves each one
  into a box of `phases_molecule_box` (15 Å) instead. In a plane-wave code the vacuum costs as much
  as the atoms, and a 30 Å box has eight times the volume, so it costs about eight times the
  memory and time.

Your own structure files in `%block phases` are run as they are, and their molecules keep the boxes
of their files.

**How the workflow asks the Materials Project.** doped is given one dopant at a time, so each dopant
gets the phases of the host's elements with that dopant alone (Ca–O–Sb, then Ca–O–Bi, and so on).
An Sb compound has nothing to do with doping with Bi. Given all the dopants at once, doped would
build one phase diagram of every element together, which with many dopants never finishes.

The workflow also makes doped's queries itself, in the way the Materials Project asks for large
downloads. It asks for every chemical system the dopants need in one request, and then for the
band gaps of those materials a few hundred at a time. It asks only for the entries doped can use
(the GGA and GGA+U hull), only for materials up to `phases_e_above_hull` plus 0.1 eV/atom above the
hull, and only for the fields doped reads. The replies are kept in `A_host/materials_project/`, so
a dopant added later costs one request for its own systems. The phases doped chooses are kept in
`A_host/phases_doped.json`, with their structures, and a later run with the same host, dopants and
`phases_e_above_hull` reads them from there and asks nothing. Delete `phases_doped.json` to make
doped choose again from the kept replies, and delete the `materials_project/` folder as well to ask
the Materials Project again.

#### A3.1: the reference energies for the screening

C3 compares the formation energies of the screened defects. For that comparison to be fair, the
reference energies must be calculated at the same cheap settings as the screening runs. A3.1
therefore uses `screen_cutoff` and `%block screen_overrides`, but not `screen_max_steps`, which is
meant for defects. Its jobs are in `A_host/jobs/ref_phases/`.

A3.1 runs a single point of the host, on A2.1's relaxed cell, and calculations of the pure elements
of the host and of each dopant. Compounds, even the host's own, run only in E1.1.

Of these energies, only the host's and those of its own elements decide anything: they set the
limits of C3's comparison across a dopant's sites, where the dopant's own chemical potential cancels
out. The dopants' elements only give the least formation energy that C3's table shows. So these
energies are needed to tens of meV per atom, not to A1's 1 meV per atom, and A3.1 keeps them cheap
in three ways:

- **One small polymorph of each element.** Of doped's polymorphs within `ref_polymorph_window`
  (0.02 eV/atom) of the lowest, A3.1 takes the one with the fewest atoms. Polymorphs can lie within
  a few meV per atom of each other, and then which one is lowest is noise. doped's lowest Na, for
  example, had α-Mn's structure, with 29 atoms in its primitive cell, against 2 for hcp Na. The
  table says where a polymorph was taken over a lower one.
- **Single points** of the structures as given (`ref_relax : none`, the default). doped's
  structures are the Materials Project's, which are already relaxed with PBE. Relaxing a cell at a
  low cut-off can go wrong, because the Pulay stress of an unconverged basis pulls the cell the
  wrong way. Na's cell once grew by two thirds while its energy rose by 0.18 eV/atom.
  `ref_relax : positions` relaxes the atoms in the given cell, and `ref_relax : cell` relaxes the
  lattice too.
- **A coarser k-point grid.** A3.1 uses A1's spacing times `ref_kspacing_factor`. A factor of 2
  gives half the k-points in each direction, an eighth in all. Molecules stay at the Γ point. The
  factor scales a spacing that was converged for the host, so if an insulating host converged on a
  coarse grid, check the metals' grids in the table.

At a low `screen_cutoff`, a hard ultrasoft potential (O, or Be with its 1s electrons in the valence)
may need a finer density grid than CASTEP's default. Otherwise its energy jumps whenever the grid
changes as a cell relaxes, and the relaxation keeps "reverting to earlier configuration" until it
runs out of steps. `fine_gmax : 35 1/ang` in `%block screen_overrides` fixes this. Only cell
relaxations (`ref_relax : cell`) need it, because single points and fixed-cell relaxations never
change the grid. It is also expensive: CASTEP's dry run of a 320-atom CaO screening cell asks for
36 GB with it, against 21 GB without.

Without `%block phases` or `phases_from : doped`, A3.1 runs nothing, and C3 makes no comparisons
across composition groups.

#### A3.2: the chemical-potential limits for the screening

A3.2 builds a phase diagram, with pymatgen, from A3.1's host and its pure elements. It needs a phase
of each pure element of the host. Each corner of the host's stability region is a limit, named after
the phases that meet there, such as `CaO-Ca` and `CaO-O2`.

This region is built against the elements alone, so it is the widest it can be. A compound of the
host's elements that is more stable, such as CaO₂ next to O₂, would make it narrower. So C3's
comparison with these limits can only keep too many defects, never too few.

Each dopant is put at the chemical potential of its pure element, which is the highest its chemical
potential can be. C3's table uses this to give each defect a least formation energy: a lower bound,
by which the defects of one dopant can be compared, even those with different numbers of dopant
atoms. C3's cut does not need it, because the dopant's chemical potential cancels between defects
with the same dopant atoms. A dopant whose pure element is not among the phases gets no chemical
potential, and C3 gives its defects no least formation energy.

`summary.txt` shows the limits as differences from the pure elements' energies. `results.json` holds
the absolute values on CASTEP's energy scale at the screening settings, which C3 uses. E1.2 works
out the limits again later, from E1.1's production energies and with the compounds included.

### Phase B: the candidates and the screening cell

Phase B builds the list of candidate defects, relaxes every one of them with MACE in a ladder of
supercell sizes, and uses those relaxations to choose the supercell that phase C screens in.

| Label | Step | What it does | What it decides |
|---|---|---|---|
| B1 | `generate` | Builds the candidate defects, from your list or by generating them. | the candidates |
| B2 | `scan` | Builds the ladder of supercell sizes and relaxes every candidate with MACE in every size. | the size at which each candidate's relaxation has converged |
| B3 | `choose` | Removes high-energy arrangements and duplicates, and chooses the screening cell. | the screening cell |

#### B1: the candidate defects

You can list the defects yourself, one per line of `%block defects`. A line names one or more
components joined by `+`:

- `Sb_Ca` is Sb on a Ca site, and `Vac_O` is an O vacancy.
- `Vac_O:2` is a vacancy on the second O site of the primitive cell.
- `Sb_Ca@2` gives the Sb a starting spin of 2.
- `Sb_Ca + Vac_O` is a pair. The second component goes on its nearest site of that kind to the
  first. With `all` on the line, every arrangement of the pair up to `pair_max_distance` apart
  becomes a candidate.
- `q=` gives the charge states to screen for that line's defects, instead of `screen_charges`:
  for example `Sb_Ca + Vac_O  all  q=-1`, or `Vac_O  q=+2,+1`.

Without the block, B1 generates the candidates itself. On each symmetry-inequivalent site of the
primitive cell it makes a vacancy (`vacancies`), a substitution by each dopant, antisites
(`antisites`) and Voronoi interstitials (`interstitials`). It then makes pairs of these: a dopant
defect with a native one (`pairs`), two native defects (`native_pairs`), and two dopant defects
(`dopant_pairs`). With `dopant_pairs : same`, only two defects of the same dopant are paired, such
as Sb_Ca + Sb_O, so that each dopant meets the host on its own. Two interstitials are never paired.
Each kind of pair gives every symmetry-distinct arrangement up to `pair_max_distance` apart.

Each candidate gets an id, `d001`, `d002` and so on, and a *composition group*. The composition
group is the net change of atoms that the defect makes to the perfect crystal. For example,
Sb_Ca + Vac_O adds one Sb and removes one Ca and one O, so its group is `+Sb-Ca-O`. Sb_O + Vac_Ca
makes the same change, so it is in the same group. Candidates in the same group contain the same
atoms, so their energies can be compared directly, without chemical potentials. C3 uses this.

The number of candidates grows quickly with each option and with `pair_max_distance`. Check the
list with `python3 dwf.py NAME B1` before you screen.

**Where a defect goes in the supercell.** Every defect cell in the workflow is built in the same
way. The first component (the anchor) and the vectors from it to the other components fix the
shape of the complex. The complex is then placed as close to the centre of the cell as the lattice
allows, using the mean position of its components. It is only ever moved, never turned. It cannot
always be exactly at the centre, because a defect has to sit on lattice sites.

#### The ladder of supercell sizes

The workflow measures a supercell's size by its *image distance* L: the shortest distance from the
defect to any of its periodic copies. `scan_lengths` (by default 8 to 20 Å in steps of 2 Å) sets
the ladder of sizes. For each length, doped finds the most compact supercell of the host whose
images are all at least that far apart, meaning the cell with the fewest atoms, whatever its shape.
For a rock-salt host these are FCC-shaped cells, which reach a given L with about 30 % fewer atoms
than cubic cells do.

With a `transform`, each size is n copies of that shape instead, with the smallest n that reaches
the length; a cubic `transform` gives cubic cells. Without doped, each size is n × n × n copies of
the primitive cell. If two lengths give the same cell, it counts once. Each size gets a tag made of
`n` and its number of atoms, such as `n144`, which is used in job names and tables.

B3 chooses the screening cell from this ladder, and C7 and C8 choose the electronic cell from it.
So the largest length sets the biggest cell C8 can use. B3 goes beyond the ladder only to find a
cell that folds the band edges onto Γ (below).

#### B2: the MACE scan of every candidate

B2 builds every candidate in every size it fits, and relaxes it with MACE. A pair fits a size only if
its components are less than half the image distance apart. The relaxations move the atoms only,
inside the host's lattice, as all the defect relaxations in phases C and D do. With a MACE job
template, they run as jobs on compute nodes.

Each relaxation starts from the ideal structure with the atoms within 4 Å of the defect moved
slightly at random (`mace_rattle`, 0.02 Å by default). The random moves are the same every time. The
reason for them is symmetry: on a symmetric site, such as an interstitial in the middle of a void,
the forces on the defect cancel exactly, so a relaxation from the ideal structure could never leave
the site, even if moving off it would lower the energy.

Each relaxation gives two numbers:

- the *relaxation energy* R, which is the energy of the ideal structure minus that of the relaxed
  one (the random moves are not counted);
- the largest displacement of the atoms at the edge of the cell, meaning those further than 35 % of
  the image distance from the defect.

**When has a candidate converged?** By default (`scan_test : line`), a candidate has converged at
the smallest size from which its relaxation energy follows the line

$$
R(N) = R_\infty - \frac{c}{N}
$$

where $N$ is the number of atoms in the cell, $R_\infty$ is the relaxation energy of an isolated
defect, and $c$ measures the strain the defect causes. To pass, that size and at least three bigger sizes
must all lie within `scan_tol` of the line fitted through them.

The reason for the line is that the supercell's lattice is fixed. A defect that strains the crystal
leaves the cell holding a stress, and the energy of that stress, $c/N$, falls off only as $1/N$. Once R
follows the line, the cell holds the defect's local relaxation, and the strain energy is all that
still changes with size. For the same reason, R can only rise with size, so a line along which R
falls by more than `scan_tol`, or whose $R_\infty$ is below −`scan_tol`, doesn't count. A fall like that
means the sizes relaxed into different minima. In one CaO run, As_Ca passed at 432 atoms on a line
that fell by 0.2 eV up to 686 atoms, with $R_\infty$ = −0.18 eV, while R was about 0.33 eV in most sizes
from 144 atoms up. Such a candidate now fails the test and is re-seeded (below), and the log names
it.

The table in `summary.txt` gives $R_\infty$, $c$, and $c/N$ in the converged size. The term $c/N$ is the strain
energy that remains in that cell. It cancels between arrangements of one composition, but not
between charge states or against the isolated components of a pair.

The other test, `scan_test : flat`, says a candidate has converged at the smallest size whose R is
within `scan_tol` of the R of every bigger size, with the edge displacement below `scan_edge_tol`.
A defect with a large strain energy may never converge this way. Sb_Ca + Vac_O in CaO, for example,
was still 0.13 eV short at 432 atoms by the flat test, while it converged at 144 atoms by the line
test.

**A candidate needs enough sizes.** The line test needs a size and three bigger ones. A pair fits
only the sizes whose image distance is more than twice its separation (plus 0.05 Å), so
`pair_max_distance` and `scan_lengths` have to agree. Before the relaxations start, B2 warns if some
pairs fit too few sizes, and says how far apart a pair the ladder can test: half the image distance
of the fourth-largest size, less 0.05 Å. For lengths of 8 to 20 Å that is 6.99 Å. `summary.txt`
marks these pairs as having too few sizes.

**Re-seeding.** A candidate that fails the test although it has enough sizes has usually reached
different minima in different sizes, rather than converging slowly. Its R jumps between
neighbouring sizes, by more than 0.3 eV for most of the failures in one CaO run. This happens
because each size is relaxed once, from nearly the ideal structure, and the cell's shape can tip the
relaxation into one minimum or another. So B2 relaxes such a candidate again in each of its other
sizes, starting from the deepest minimum it reached. That is the relaxed structure of the size
whose R lies furthest above the trend with size, carried into each other cell around the defect. In
each size, B2 keeps whichever relaxation went deeper, by more than 5 meV, and marks it with `^` in
the table. It then tests the candidate again, and the log says how many converged this time. This
costs one more round of MACE jobs, for the failures only.

Re-seeding only puts every size into the same minimum. A candidate that sits in the same shallow
minimum in every size passes as it is: finding lower minima is C4's job. A candidate that still has
not converged is dropped by B3 (`scan_unconverged : drop`, the default), or counted as needing the
largest size (`scan_unconverged : largest`).

`summary.txt` has a table of every candidate's relaxation energy in every size. With `mace : false`
or `scan : false`, B2 only builds the ladder, and B3 uses `screen_min_image` or `supercell`.

#### B3: choosing the screening cell

Phase C builds every candidate in one supercell, the *screening cell*, so that the energies of
arrangements in the same composition group can be compared directly. B3 chooses that cell in two
stages: first it removes the candidates phase C needn't screen, and then it chooses the size.

**First, it removes high-energy arrangements.** With `configuration_margin` set, B3 removes the
arrangements whose MACE energy is more than the margin above the lowest arrangement of their
composition group. Each group's arrangements are compared in the biggest size in which B2 relaxed
all of them, because those energies are the nearest to an isolated defect's. C1 leaves the removed
arrangements out. The cell is then sized for the rest, so an arrangement that strains the crystal
but is removed anyway cannot make every C2 run pay for a bigger cell. `summary.txt` lists the
removed arrangements and, when the removal made the cell smaller, the cell it would otherwise have
been.

**It also removes duplicates.** Relaxations from different starting arrangements often end in the
same minimum. An interstitial can fall into a nearby vacancy, so that the pair becomes a plain
substitution, and a host atom on the wrong sublattice usually leaves its site. Without a check,
phase C would screen the same structure several times under different names. So, with MACE, B3
compares the candidates still in within each composition group, in the same size as
`configuration_margin` uses, using the structures B2's relaxations ended in there. It compares only
candidates whose MACE energies there lie within 0.02 eV of each other, and it uses the same
structure matching as C3: pymatgen's StructureMatcher with tight tolerances, which tries the
rotations that map that cell onto itself. When several candidates have the same structure, B3 keeps
the one that comes first in B1's order, which is usually the simplest label, and leaves the others
out. Candidates with different charge states of their own (`q=` in `%block defects`) are never
treated as duplicates of each other.

B3 also removes a native pair that adds and removes no atoms, such as a Frenkel pair or an antisite
pair, if its relaxed structure is the perfect crystal. Its two components have recombined, and no
defect is left.

`summary.txt` lists both, naming for each duplicate the candidate kept in its place. C1 leaves them
out, and the screening cell is sized for the rest. In the CaO screen, an estimate from C2's input
structures found about 300 of the 2,093 candidates the cut kept relaxing into the same structure as
another candidate, and all 7 native pairs it kept relaxing back into the perfect crystal.

**Then it chooses the size.** The screening cell is the smallest size of the ladder that meets two
conditions.

1. **It is big enough for most candidates.** It must reach the converged size (from B2) of a share
   `screen_coverage` of the candidates it will screen, by default 95 %. It must also be at least
   `screen_min_image`, if you give it.
2. **It folds every valley of both band edges onto Γ.** The screening runs use only the Γ point, so
   they only see the host states whose k-points fold onto the Γ point of the supercell. A band edge
   away from Γ usually comes as a set of symmetry-equivalent k-points, called *valleys*. The X point
   of rock salt, for example, has three. A k-point folds onto Γ when $\mathbf{k}P^{\mathsf{T}}$ is a whole-number
   vector, where $\mathbf{k}$ holds its fractional coordinates and $P$ is the supercell matrix. A cell that folds only some of the valleys sees too wide a gap,
   so the levels near that band edge are measured against an edge that is too far out, and a shallow
   state made of all the valleys gets the wrong make-up. CaO's conduction-band minimum is at X in
   PBE. The FCC-shaped cells of 320 and 432 atoms fold all three X points, while the 144-, 240- and
   384-atom cells do not; a cubic `transform` folds them in every size. If no size from the needed
   one upwards folds them, B3 tries the most compact cells for longer lengths, 0.5 Å at a time, and
   adds the first one that folds to the ladder.

Folding can make the screening cell bigger than `screen_coverage` alone would. B3's table says when
it did, its table of sizes has a `folds` column, and the band-edge table gives how many of each
edge's valleys the cell folds, such as `3 of 3`.

B3's part of `summary.txt` also describes the screening cell itself. It gives the supercell matrix
P, the three lattice vectors in Å with their lengths, the angles between them, and the cell's
volume. It then lists every band-edge k-point twice: in fractional coordinates of the primitive
reciprocal lattice, and in those of the screening cell's reciprocal lattice, which are P times the
first. A k-point folds onto Γ when the second set is all whole numbers.

B3 does not estimate how far a defect's states reach their periodic images in this cell. C7
measures that on the survivors, and chooses the electronic cell from what it finds.

**Why not a cell big enough for every candidate?** The remaining candidates converged only in a
bigger size, and are screened in this cell all the same. A cell big enough for all of them would be
set by the few that strain the crystal most, while every C2 run pays for it, roughly as the cube of
the number of atoms. In the CaO screen, 2,007 of the 2,076 candidates to be screened (96.7 %) had
converged by the 320-atom cell. The other 69 miss a median 0.10 eV of their MACE relaxation energy
there, and 19 of them miss more than `hull_margin`.

`summary.txt` shows the trade-off as a table. For each size it gives how many candidates have
converged by it, and for the rest, the relaxation energy they miss there (their R in their converged
size minus their R in that size): its median and largest, how many miss more than `hull_margin`, and
how many pairs are too far apart to fit. It then lists the candidates screened in a cell smaller than
they need, largest miss first. A large miss usually means a different minimum in the smaller cell,
rather than slow convergence, so C1 also relaxes each of these candidates from its structure in its
converged size, and keeps the deeper result.

With fewer than 20 candidates, 0.95 means every one. `screen_coverage : 1` sizes the cell for every
candidate.

**Candidates that never converged.** A candidate that B2 did not converge is dropped by default
(`scan_unconverged : drop`). C1 leaves it out and it is not counted for `screen_coverage`, and
`summary.txt` lists these candidates. As a consequence, with the line test the screening cell is at
most the fourth-largest size, or the first size from there upwards that folds the band edges, or
`screen_min_image`. B3's table says so under its sizes. With `scan_unconverged : largest`, such a
candidate is screened, and counts as needing the largest size, so with `screen_coverage : 1` a single
one puts every C2 run into the largest cell.

**Choosing the cell yourself.** A `screen_min_image` beyond the ladder gets a cell of its own.
`supercell` fixes the screening cell, either as a length (`supercell : 14 ang`) or as n copies of
`transform` (`supercell : 3`). B3 warns if your cell does not fold every valley, and drops nothing.

`summary.txt` also lists the pairs whose components are more than half the chosen cell's image
distance apart. These do not fit, and C1 leaves them out, so a smaller cell leaves out more of the
widely separated pairs.

### Phase C: the screening, ground states and excited states

Phase C narrows thousands of candidates down to the few worth production calculations. It works in
four stages.

1. **Screening (C1 to C3).** Every candidate gets one cheap CASTEP relaxation at the Γ point in each
   charge state. The candidates that are low in formation energy and have the properties you ask
   for survive.
2. **Ground states (C4 to C6).** Each survivor's structure is distorted in many ways, the
   distortions are relaxed with MACE, and the lowest structures that search finds are relaxed again
   with CASTEP, in every charge state. The lowest structure of each charge state is its ground state.
3. **The electronic cell (C7 and C8).** C7 measures how far each survivor's defect levels spread
   across k-points, and C8 chooses the smallest supercell in which none of them spreads.
4. **Excited states (C9).** In that cell, the triplet ground states are excited with ΔSCF. Only the
   defects with an excitation that passes go on to phase D, together with every native defect,
   which phase E needs for the Fermi level.

C1 to C6 all work in the screening cell chosen by B3, which keeps the cost of screening every
candidate down. C10 is an optional test of how big an error the screening cell makes.

| Label | Step | What it does | What it decides |
|---|---|---|---|
| C1 | `prerelax` | Builds every candidate in the screening cell and relaxes it with MACE. | leaves out pairs that don't fit and the arrangements B3 removed |
| C2 | `screen` | Runs one cheap Γ-point CASTEP relaxation per candidate and charge state, starting from a triplet. | nothing (it warns if the band edges don't fold onto Γ) |
| C3 | `filter` | Compares formation energies, removes duplicates, applies your property filters, and chooses each survivor's charge states. | which candidates survive, and in which charge states |
| C4 | `distort` | Makes ShakeNBreak's distortions of each survivor in every charge state and relaxes them all with MACE. | the lowest distinct MACE minima that C5 relaxes |
| C5 | `drelax` | Relaxes those minima with CASTEP in each charge state, and ranks them against the screened structure. | nothing (it reports where a minimum beat the screened structure) |
| C6 | `rank` | Ranks the structures, and tries each winning structure in the defect's other charge states. | the ground-state structures of each charge state |
| C7 | `spread` | Measures how far each survivor's defect levels spread across k-points, from the screening cell upwards. | which sizes each charge state's levels are flat in |
| C8 | `electronic` | Chooses the electronic cell. | the smallest size in which no survivor's levels spread |
| C9 | `excite` | Relaxes the ground states in the electronic cell, finds their defect levels, and calculates their excited states. | which defects go on to phase D |
| C10 | `validate` | Optional. Tests the screening cell's finite-size error. | nothing later uses it |

The CASTEP jobs of C2, C3, C5, C6, C7 and C9 use the settings of `%block runner_screen`, changed for
one step by that step's own block. By default they are never restarted, and a job that fails is
marked as failed while the others carry on. `--resubmit-failed` tries failed jobs again. C4's MACE
relaxations run like B2's and C1's, with `%block runner_distort` for settings of their own.

#### C1: building and pre-relaxing the candidates

C1 builds each candidate in the screening cell. A pair whose components are more than half the
cell's image distance apart does not fit, and is left out. So are the arrangements that B3 removed
and the candidates it dropped as never converged, or found to be duplicates.

With `mace : true`, each candidate is relaxed with MACE, in the same way as in B2. If the screening
cell is one of B2's sizes, B2 has already made this relaxation, and C1 reads it from
`B_candidates/mace/`. Otherwise C1 runs it, as jobs on compute nodes if you gave a MACE job template.

Two kinds of candidate get a second relaxation, and keep whichever goes deeper:

- A candidate that B2 re-seeded is also relaxed from the deepest minimum B2 found for it, carried
  into the screening cell.
- A candidate that is screened in a cell smaller than its converged size is also relaxed from B2's
  relaxation in its converged size. B2 relaxed it in the screening cell only from the ideal
  structure, which may have fallen into a shallower minimum there than in the bigger cell.

The log says how many of each went deeper, and by how much.

Without B2's scan (`scan : false`), B3 has no energies to remove arrangements with, so C1 does it
itself. It drops the arrangements whose MACE energy in the screening cell is more than
`configuration_margin` above the lowest of their composition group, before any CASTEP run. MACE
knows nothing of charge or spin, so keep the margin generous.

#### C2: the screening runs

For each candidate, each charge state and each starting spin, C2 runs one CASTEP relaxation at the Γ
point, without symmetry. The charge states are the candidate's own `q=` from `%block defects`, or
else `screen_charges`. The runs use the cheap screening settings: `screen_cutoff` (by default the
production cut-off), at most `screen_max_steps` geometry steps, and anything in
`%block screen_overrides`.

**The starting spin** (`screen_spins`). By default each charge state starts once, as a triplet
(`spin : 2`, two unpaired electrons), because a triplet ground state is what the screening looks
for. If the number of electrons is odd, a triplet is impossible, and the run starts as a doublet
(`spin : 1`) instead. With `low`, each charge state starts from the lowest spin its electron count
allows (0 or 1). With `both`, it runs from that spin and from that spin plus 2. The spin is set as
`spin` in the `.param` and as `SPIN=` on the defect's first atom. It is only a starting value:
CASTEP may end in another spin state, and the results record the final spin.

**The reference.** The pristine supercell gets a single point at the same settings. Its band edges
at Γ are the reference against which C2 measures the defect levels.

**What each run records.** Each run records its energy (only if its last SCF cycle converged), its
final spin, and its defect levels in the gap. A level counts as being in the gap if it lies more
than `level_margin` inside the pristine cell's band edges. The run also records any electrons it
left in the conduction band, and any holes it left in the valence band: the carriers that the levels
inside the gap could not hold, counted over both spin channels from the run's `.bands` file.

**Band states.** A run with at least half an electron or half a hole in a band is called a *band
state*. Its extra electron, or hole, went into a band instead of into a defect level. Its energy is
therefore the energy of the defect with one charge less plus a free carrier, and C3 does not judge
the candidate on it. A band state can mean two things:

- The run settled in the wrong structure. Sb_Ca + Vac_O in its −1 state, relaxed from the MACE
  structure with Sb on its site, puts its fourth electron in the Ca 3d conduction band. With Sb
  moved towards the vacancy, as in ADAQ's structure, the −1 state binds it.
- The defect's level lies above PBE's conduction-band edge, where only a functional with a wider gap
  could bind it.

**A check on folding.** C2 compares the pristine screening cell's gap at Γ with A2.2's gap. If it is
more than 0.05 eV wider, a band edge has not folded onto Γ in this cell, and C2 warns you. B3's
table says which.

**Lighter files.** C2's runs, and the single points of `screen_levelless` and of C3's band-state
test, write no checkpoint (`write_checkpoint : none`) and no `.cst_esp` file
(`write_cst_esp : false`). Nothing carries on from them, and a few hundred atoms' `.check` file is
several GB, rewritten as the relaxation goes, so a few hundred jobs at once can fill a disk quota.
They keep their `.bands`, `.geom` and `.castep` files (and `.pdos_weights` where written), a few MB
per relaxation. A run that runs out of time carries on from its last geometry step instead of from a
checkpoint. These runs also skip the finite basis set correction (`finite_basis_corr : 0`), whatever
the production `.param` says. That correction runs extra SCF cycles at lower cut-offs, and it
corrects only the stress, which a fixed cell does not use, and a corrected total energy, which
nothing reads. `%block screen_overrides` can set any of these keywords. C5 to C9 and the production
runs keep their `.check` files, because their restarts and C9's excited states start from them.

#### Screening only the neutral state first (`screen_levelless : neutral`)

Many candidates, such as an isovalent substitution, have no defect levels near the gap at all. Their
charged states can only put the extra electron or hole into a band, and C3 would throw those runs
away. `screen_levelless : neutral` saves these runs.

With this setting, C2 first screens every candidate's neutral state, together with the pristine
cell. A candidate is called *level-less* if all three of these are true:

- its neutral run has no level in the gap;
- its neutral run leaves no carriers in the bands;
- a single point of its relaxed neutral structure, which writes each band's weight on every atom,
  shows no state on the defect within `carrier_reach` of either band edge. That means none of the
  empty states from the CBM up to `carrier_reach` above it (where a −1 state would put its electron),
  and none of the occupied states from the VBM down to `carrier_reach` below it (where a +1 state
  would leave its hole), is on the defect.

Here a state counts as being on the defect if its participation number (see C9) is at most
`carrier_fraction` of the cell's atoms. This check does not use `local_rule`. These single points
run in `C_screen/jobs/levelless/`.

A level-less candidate's charged states would leave their carrier in a band, spread through the
cell. C3's hull leaves such band states out, and its band-state test would turn them down. An extra
carrier spread through the cell hardly moves the atoms, so the neutral structure's states are what
that test would see. So only the charged runs that C3 would throw away are skipped.

Every other candidate gets all of `screen_charges`: one with a gap level, a carrier in a band, or a
state on the defect near a band edge. So do native defects, because phase E needs their charge
states, and candidates with their own `q=`, from the start. A candidate whose neutral run or single
point gave nothing to judge gets all of them too. A level-less candidate still takes part in C3's
comparisons with its neutral state, because it may be its group's lowest arrangement.

This setting needs `distort_charges : relevant`, because the band-state test belongs to that mode,
and it needs 0 in `screen_charges`. Each single point's verdict is kept next to it in
`edge_states.json`, and its `.pdos_weights` file, tens of MB for a few hundred atoms, is deleted.
`summary.txt` has a table of how many candidates were level-less, and why the others were not.

What this can miss is a carrier that settles on the defect only once the structure relaxes in that
charge state, such as a self-trapped polaron, which PBE rarely gives. A DX-like centre starts from a
shallow donor, whose neutral state leaves its electron in a band, so it gets all its charge states.
The setting costs two extra rounds in the queue (the single points, then the charged runs), and
`--prepare-only` prepares only the first round.

#### C3: the filter

C3 decides which candidates survive the screening, and in which charge states. It works through six
stages.

1. **The best run of each charge state.** For each candidate and charge state, C3 takes its
   screening run, or the lowest of its runs with `screen_spins : both`. If that run is a band state,
   the charge state is *in a band*. It takes no part in the hull or the property filters, which use
   only the candidate's *bound* charge states. Stage 6 decides whether it goes on.

2. **The defect hull.** Within a composition group, C3 works out the formation energy of every
   arrangement in every bound charge state, as a function of the Fermi level across the gap. The
   host's energy and the chemical potentials are left out, because they are the same for every
   member of the group. What remains is
   $$
   E + E_{\text{corr}} + q\,(E_{\text{VBM}} + E_F)
   $$
   where $E$ is the run's energy, $q$ its charge, $E_{\text{VBM}}$ the valence band maximum,
   $E_F$ the Fermi level measured from the VBM, and $E_{\text{corr}}$ the charge correction in the
   screening cell (`charge_correction`, with ε₀ from A2.3). Without the correction, different charge
   states could not be compared. An arrangement is kept if its lowest formation energy comes within
   `hull_margin` of the group's lowest somewhere in the gap. An arrangement with no bound charge state
   cannot be judged this way, and stage 6 decides whether it stays. A candidate's *stable* charge
   states are its bound ones that are its lowest somewhere in the gap.

   The gap is `gap` if you give it (an experimental or hybrid-functional value), and otherwise the
   screening cell's own. A PBE gap is too narrow: CaO's PBE gap at Γ is 3.64 eV, against a measured
   7.1 eV. Without `gap`, a bound charge state that only becomes the lowest above PBE's
   conduction-band edge would never count as stable. Beyond that edge, the formation energies are the
   PBE ones carried on as the straight lines in $E_F$ that they are. A band state's line is the band
   edge carried on, which is why a band state cannot count. The gap levels themselves (for
   `require_gap_states`) are still those inside the screening cell's band edges.

3. **Across a dopant's sites.** Defects that contain the same dopant atoms compete for those atoms,
   whatever host atoms they add or remove. For example, Sb_Ca, Sb_O, Sb_i and Sb_Ca + Vac_O all
   contain one Sb. Between them, the dopant's chemical potential cancels, so only the chemical
   potentials of the host's elements matter. C3 computes each defect's formation energy
   $$
   E_f = E + E_{\text{corr}} - E_{\text{host}} - \sum_i n_i \mu_i + q\,(E_{\text{VBM}} + E_F)
   $$
   where $E_{\text{host}}$ is the energy of C2's pristine screening cell, $n_i$ is the number of atoms
   of element $i$ added (negative if removed), and $\mu_i$ is that element's chemical potential. It
   evaluates this over the host's whole stability region (every mixture of A3.2's limits) and the gap
   of stage 2. A defect is dropped if it stays more than `site_margin` (0.5 eV) above the lowest of
   its set everywhere in that region and gap. So each set keeps at least its lowest defect. The
   formation energies are straight lines in the mixture of limits and in $E_F$, so linear programming
   finds exactly where each one comes closest; the table's `above site` column shows it. A3.2's region
   is the widest it can be, so this cut can only keep too much. Native defects are not compared this
   way, because they compete for no dopant, and a defect alone in its set passes.

   The table also gives each defect's least formation energy (the `least E_f` column), at the best
   limit and Fermi level, with the dopants at their pure elements. That is the highest the dopants'
   chemical potentials can be, so it is a lower bound, by which a dopant's defects can be compared,
   including those with different numbers of dopant atoms. Nothing is dropped on it. A defect whose
   dopant has no pure element among A3's phases gets none. Without A3's phases, this stage makes no
   cut. The screening settings (a lower cut-off, Γ only, few geometry steps) can put formation
   energies some tenths of an eV off, so keep `site_margin` loose enough for that.

4. **Duplicates.** An arrangement that relaxed into the same structure as a lower one of its group is
   dropped. "Lower" here means lower in charge-corrected formation energy.

5. **Property filters.** Each of these must be met by a stable charge state:
   - `require_gap_states` asks for occupied gap levels, empty ones, or both;
   - `require_spin` asks for a final spin, such as 2 for a triplet;
   - `require_bound` asks a pair to be bound against its separate components somewhere in the gap.

   A candidate that fails these filters, but has a band state that stage 6 carries on, is kept as
   *pending*, because once bound that state might have the property. Sb_Ca + Vac_O is an example: its
   triplet is its −1 state. In a host where PBE leaves many charge states in the bands, these filters
   therefore drop fewer candidates. With `excite : true` (the default), native defects skip the
   property filters (but not the hull or the duplicate check), so that they reach phase D for the
   Fermi level in E3.

6. **The charge states carried on.** With `distort_charges : relevant` (the default), a survivor
   carries these charge states on to the distortions of C4:
   - its stable charge states;
   - its other bound charge states whose formation energy comes within `charge_margin` (0.5 eV) of
     its lowest somewhere in the gap, because a distortion can lower a charge state by about that
     much and so make it stable (CaO:Sb's neutral state gained 0.34 eV in C5);
   - a band state one charge beyond a stable one at a band edge, if its carrier is shallow and on the
     defect. That means one more electron than the state that is stable at the top of the gap, or one
     more hole than the state that is stable at the bottom. A candidate with no bound charge state
     carries on every band state that passes.

   The last kind needs a test, because a distortion can bind a carrier that sits shallow and on the
   defect, as it binds Sb_Ca + Vac_O's fourth electron in its −1 state, while a carrier deep in a band
   or spread through the cell is free, and no distortion of the defect is likely to bind it. This is
   the *band-state test*. C3 runs a Γ-point single point of the screened structure, at the screening
   settings, which writes each band's weight on every atom (`pdos_calculate_weights`). These jobs are
   in `C_screen/jobs/filter/`. The carriers are in the bands where C2 counts them. The state carries
   on if the deepest carrier lies at most `carrier_reach` (1 eV) inside its band, and if every carrier
   is on the defect by the rule in `local_rule` (see C9; by default, spread over at most
   `carrier_fraction`, 0.2, of the cell's atoms). C3's table gives each carrier's local enhancement
   beside its participation number, whatever the rule. A single point that fails, or whose carriers
   settle into gap levels, carries the state on without a verdict.

   Only a band state that carries on can keep a candidate that fails the property filters (as
   pending), or one with no bound charge state. A candidate with no bound charge state and no band
   state carried on is dropped. A `gap` wider than PBE's makes more of the bound charge states
   stable, so they carry on by their energies.

   Two simpler modes make no single points. `distort_charges : stable` carries on the stable charge
   states and every band state. `distort_charges : screened` carries on every charge state with a
   usable energy. In both, any band state keeps a candidate as pending, and a candidate with no bound
   charge state is kept.

`summary.txt` gives every candidate's verdict and the reason for it, how far it is above the lowest
defect with its dopant atoms, its least formation energy, the charge states it carries on, its
charge states in a band (with the electrons, e, or holes, h, left there), each band-state test (how
far inside the band the carriers lie, and how spread out they are), and the charge correction for
each |q| in the screening cell.

C3 is the only screening step that compares different charge states, so it is the only one that
needs the charge correction. C2, C5, C6 and C9 compare structures of one charge state in one cell,
where the correction is the same for all of them, and C4's MACE knows nothing of charge.

#### C4: searching for distortions with MACE

A defect's lowest-energy structure is often a distortion that a relaxation from the ideal structure
cannot find, because the relaxation stops in the nearest minimum. C4 searches for such distortions
by trying many starting structures.

For each survivor and charge state, C4 starts from its screened structure from C2, called the
*start*. ShakeNBreak moves the nearest neighbours of one point in or out by each factor in
`distortions` (by default ShakeNBreak's own, −0.6 to 0.6 in steps of 0.1), and rattles the other
atoms at random (`rattle_stdev`, `rattle_dmin`).

How many neighbours are moved is ShakeNBreak's count for that charge state, worked out from the
oxidation states in `%block oxidation_states`, or else from pymatgen's guess. Adding or removing
electrons changes the count, so each charge state has its own: Sb_Ca + Vac_O moves 4 neighbours in
−1, 3 in 0 and 2 in +1. A charge state with no neighbours to move is only rattled.

The point the distortions are made around is set by `distort_around`. With `auto`, the default:

- a single defect is distorted around its own site;
- a complex whose components are all nearest neighbours (within 1.25 host bond lengths of each other)
  is distorted around its centre. For Sb_Ca + Vac_O, that is the midpoint of the Ca and O sites. Sb
  is the atom nearest to it, so a compression moves Sb towards the vacancy (by 0.36 Å at −0.3),
  where ADAQ's −1 structure has it, and a stretch moves Sb away;
- a more spread-out complex is distorted around each component in turn, the dopant and then the
  vacant site, because its centre is surrounded by atoms of neither. That gives twice as many
  structures, named `..._c1_...` and `..._c2_...`.

`centre` and `each` use one of these for every complex. `anchor` uses the first component's atom
(or its vacant site), and `vacancy` uses the vacant site (or the first atom, for a defect without a
vacancy).

**Searching with MACE.** With `mace : true`, the default, all of these structures, from every charge
state the defect carries, are relaxed with MACE, and so are the starts. The relaxations move the
atoms only, with the cell fixed, and each is saved in its own file in `C_screen/mace/`. MACE knows
nothing of charge or spin, so all of a defect's relaxations lie on one energy surface, whichever
charge state they came from. They are therefore *pooled*: relaxations that ended in the same
structure are merged (by pymatgen's StructureMatcher, comparing only structures within 0.05 eV of
each other), and the `distort_starts` (2) lowest distinct minima are kept. A structure found from one
charge state's distortions is thus tried in every charge state, and each charge state's own
neighbour count widens the search for all of them, at MACE's cost rather than CASTEP's.

MACE's limits matter here. It cannot see charge, so a distortion that only a bound carrier drives,
such as the one in Sb_Ca + Vac_O's −1 state, may not stand out in its search. That case is left to
C5's relaxation of the start in that charge state, and to C6's sharing. Nor are a foundation model's
minima the same as DFT's: on V_Sb they lay 0.2 to 0.4 Å from DFT's, and DFT relaxations started from
them could miss the DFT ground state (Wang, Mosquera-Lois and Walsh, PRX Energy 2026). So the MACE
minima are only starting points, and the start is always kept beside them.

C4's table lists each defect's lowest minima (at least five, then how many more there were): each
one's energy above the lowest, its MACE energy, how many relaxations ended there and which ones
(charge state and distortion), and whether it was kept.

With `mace : false` there is no search. C5 relaxes every distortion with CASTEP instead, each in its
own charge state (named like `d001_qm1_bm0.40`), and `distortions` defaults to `-0.4 -0.2 0.2 0.4`.
That is useful for comparing against the MACE search on a few defects.

#### C5: relaxing the distortions with CASTEP

For each survivor and charge state, C5 relaxes C4's kept minima with CASTEP, in that charge state,
at the screening settings and the Γ point, starting from the screened run's final spin. These runs
are named like `d001_qm1_m1` and `d001_qm1_m2`. By default that is two relaxations per charge state,
beside the screened run, which every new structure has to beat. Their defect levels and band carriers
are measured against the screening cell's band edges from C2. Each run's `.castep` file keeps every
geometry step, with its energy and forces.

C5's part of `C_screen/summary.txt` ranks the results, so that you can look at what the search found
before C6 tries the winners in other charge states (stop there with `--until C5`).

- The first table has one line per survivor and charge state. It gives the start's energy, the
  lowest energy, the gain, which run gave it (`start`, `MACE 1`, `MACE 2` and so on), how many
  distinct structures and failed runs there were, and a verdict. The verdict is `NEW MINIMUM` when
  the lowest structure is not the start's and beats it by `distortion_min_gain`. Otherwise it is
  `the start is the lowest` or `lower by less than ...`.
- The second table lists every relaxation of each charge state, lowest first. It gives the energy
  relative to the start, the energy, the final spin, the number of steps, whether it finished
  relaxing, and a letter shared by runs that ended in the same structure (A for the lowest). Runs
  without a usable energy come last, with the reason and the lowest energy among their steps whose
  SCF converged, which shows whether a failed run was heading below the others. A run that had steps
  whose SCF did not converge says how many: CASTEP prints an energy and forces for such a step and
  carries on.

#### C6: choosing the ground states

For each survivor and charge state, C6 pools C5's relaxations with the screened run. It merges
identical structures (by pymatgen's StructureMatcher, with tight tolerances) and ranks the rest by
energy.

A structure that beats the screened one by `distortion_min_gain` is also relaxed in the defect's
other charge states, in the same cell. These jobs are in `C_screen/jobs/share_<n>/`. The sharing
repeats for up to `share_rounds` rounds, or until nothing new turns up. The lowest `keep_structures`
structures of each charge state go on to C7 and C9.

#### Why the electronic cell is chosen after C6

C2 runs every candidate in every charge state, so the screening cell sets most of the cost of the
screening. B3 makes it the smallest cell that holds most candidates' relaxations and folds every
band-edge valley onto Γ. C4 to C6, the search for each survivor's ground states, stay in that cell,
where distortions and relaxations cost the least.

What the screening cell does not promise is that a defect's states are clear of their periodic
images. A state that reaches its images spreads into a narrow band, and a Γ-point run sees only one
point of that band. For an s-like level, that point is the deepest, so the level looks deeper than it
is. C7 measures this spread on the survivors' ground states, and C8 takes the first size in which no
level spreads by more than `band_spread_tol`. C9 and phases D, E and F work in that cell. Only C10,
which tests the screening cell, goes back to it.

Searching in the screening cell has a price. A carrier that binds only in a bigger cell, because its
level is close to a band edge, stays in a band during C4 to C6, so the distortion it would drive is
not searched for. C9 relaxes C6's structures again in the electronic cell, where the carrier can
bind, but it starts only from C6's structures. In CaO:Sb, for example, the −1 state of Sb_Ca + Vac_O
left its fourth electron in the conduction band in the 144-atom cell, which folds only one of the
three X points. B3's folding requirement takes CaO's screening cell to at least 320 atoms (with
doped's cells), which folds all three.

#### C7: how far the defect levels spread

In a periodic supercell, a defect's state can reach the copies of the defect in the neighbouring
cells. When it does, each of its levels spreads into a narrow band. A Γ-point calculation sees only
one point of that band, and the screening accepts that. C7 measures the spread directly, so that the
later steps can work in a cell where it no longer matters.

For each survivor and charge state, C7 takes the lowest structure C6 kept, and runs a single point
at the screening settings with a 2×2×2 Monkhorst–Pack grid that leaves out Γ. The single point also
writes each band's weight on every atom. Beside these, it runs a Γ-point single point of the pristine
cell for the band edges. The jobs are in `C_screen/jobs/spread/<size>/`.

C7 finds the defect levels in the same way as C9 does (see below): the bands that are on the
defect, inside the gap or up to `excite_reach` inside a band. It then follows each level across the
k-points. A charge state is *flat* if every one of its levels stays on the defect at every k-point,
and spreads by at most `band_spread_tol` (0.05 eV), where the spread is the highest energy of the
level minus its lowest. The spread measures the coupling between the defect and its images directly,
without any model of how the state decays.

C7 starts in the screening cell. The charge states that spread there are measured again in the next
size of the ladder that folds every band-edge valley onto Γ, and so on, until none spreads. A charge
state that is flat is not measured again. A run that fails is reported, leaves its charge state
unmeasured, and does not make the cell bigger. If some charge states still spread in the largest
folding size of the ladder, that size is taken, with a warning; a longer `scan_lengths` gives bigger
sizes to try.

C7's table gives each charge state's largest spread in each size it ran in, and why it counts as
spread there. If you give `electronic_cell`, C7 measures nothing.

#### C8: the electronic cell

The electronic cell is the size C7 found: the smallest, from the screening cell upwards, in which no
survivor's defect levels spread. C9's excited states and phase D's production runs are calculated in
it, and so E's formation energies and F's lineshapes come from it too.

`electronic_cell` fixes the electronic cell yourself: a length, n copies of `transform`, or
`screening` for the screening cell. C8 warns if the cell you give does not fold every valley of the
band edges onto Γ.

#### C9: the excited states

C9 (`excite : true`, the default) calculates the excited states of the survivors, in the electronic
cell, at the screening settings: the Γ point, `screen_cutoff` and `%block screen_overrides`, with
`metals_method : dm` (which CASTEP's ΔSCF needs) and `%block excite_overrides` on top. It runs in
three batches.

**Batch 1: the ground states** (`C_screen/jobs/excite_relax/`). C9 runs the pristine electronic cell
for its band edges. It carries every structure C6 kept into the electronic cell, unless the
electronic cell is the screening cell, and relaxes it. The lowest structure that relaxes is the
ground state of its charge state; this can change C6's order. A ground state is flagged `moved` if
it slid more than 0.2 Å from where it started.

Two kinds of ground state are not excited:

- A charge state that leaves an electron in the conduction band or a hole in the valence band (a
  band state, as in C2) is *pending*. PBE cannot place its level, so it is left for a hybrid-functional
  calculation later, and E4 lists it.
- A ground state whose final spin is further than `spin_tol` (0.3) from `excite_spin` is not excited.
  `excite_spin` is 2 by default, a triplet, counted as CASTEP counts spin (in unpaired electrons);
  `any` excites every spin. Such a ground state still goes on to phase D if its defect passes, for
  phase E.

**Batch 2: the defect levels** (`C_screen/jobs/excite_gs/`). C9 runs a single point of each remaining
ground state with `pdos_calculate_weights : true`. This makes CASTEP write a `.pdos_weights` file,
which holds the weight of every band on every atomic orbital. The workflow adds up each band's
weights atom by atom, and uses them in two ways to decide whether the band is on the defect.

- **The participation number** counts roughly how many atoms a band is spread over:
  $$
  P_n = \frac{\left(\sum_i w_{n,i}\right)^2}{\sum_i w_{n,i}^2}
  $$
  where $w_{n,i}$ is the weight of band $n$ on atom $i$ and the sums run over every atom in the
  cell. $P_n$ is 1 for a band on a single atom, and $M$ for a band spread evenly over $M$ atoms. A band
  counts as localised if $P_n$ is at most `local_fraction` (0.2) of the cell's atoms.

- **The local enhancement** says whether the band's weight sits around the defect. The *defect
  region* is the set of atoms within `local_radius` of any of the defect's sites, a vacant site
  included. By default `local_radius` is 1.5 host nearest-neighbour distances, which in rock salt
  takes in the first two shells of neighbours. Then
  $$
  \eta_n = \frac{\text{share of band } n\text{'s weight in the region}}{\text{share of the cell's atoms in the region}}
  $$
  A band spread evenly through the cell has $\eta_n = 1$. A band wholly inside the region has the
  largest value possible, which is 1 over the region's share of the atoms: about 8 for a
  nearest-neighbour pair in a 215-atom cell, and about 12 in a 320-atom cell. A threshold on $\eta_n$
  is therefore a threshold for one cell size.

The two measures differ in what they can see. The participation number says how spread out a band
is, but not where it is. The local enhancement says where. A shallow state spread over tens of atoms
around the defect scores high, while a host band spread over as many atoms elsewhere scores low. The
local enhancement also copes with a defect level inside a band, which mixes with the host states at
the same energy. When n bands share such a level, each band's enhancement falls by about a factor of
n, while each band also spreads through the cell, so its participation number jumps to hundreds of
atoms.

`local_rule` decides which measure counts:

- `participation` (the default) uses the participation number alone. The local enhancement is only
  reported, so that you can compare the two in C3's and C9's tables.
- `either` counts a band as on the defect if either its participation number passes, or its local
  enhancement is at least `local_enhancement` (3).
- `enhancement` uses the local enhancement alone.

C7 and D2 find the levels in the same way. To place the weights on atoms, the workflow assumes
CASTEP's numbering: species in order of increasing atomic number, and atoms within a species in the
order of the `.cell` file. If a file's counts don't match the structure, only the participation
number is used.

The *defect levels* are the bands that are on the defect and lie either inside the gap or up to
`excite_reach` (1 eV) inside a band. The second part matters because PBE's gap is far too narrow
(3.6 eV for CaO, against 7.1 eV measured), and it pushes many empty defect levels into the
conduction band, where they are still resonances localised on the defect. Choosing levels by where
they are in space, rather than by their place in the PBE gap, keeps those levels, which a rule based
only on the gap would throw away. ADAQ, which faces the same problem, also keeps excitations whose
states are localised.

In each spin channel, the excitation goes from the highest occupied defect level to the lowest empty
one that is at least 0.1 eV higher. The excitation keeps its spin, so a triplet stays a triplet. The
single point's `.check` file is kept even with `delete_check : true`, because the excited state starts
from it. Once you are happy with C9's results, you can delete `C_screen/jobs/excite_gs/*/*.check` to
save space.

**Batch 3: the excited states** (`C_screen/jobs/excite/`). C9 runs CASTEP's simple ΔSCF, which
empties the occupied band and fills the empty one (`calculate_deltascf : true`,
`deltascf_method : simple`, and the two bands' occupations in `%block deltascf_constraints`). It
starts from the ground state's `.check` file, and with `excite_relax : true` (the default) it
relaxes the excited state. From the two states it works out:

- the **ZPL**: the relaxed excited state's energy minus the ground state's;
- the **vertical absorption energy** $E_{\text{abs}}$: the excited state's first SCF energy, at the
  ground state's structure, minus the ground state's energy;
- **ΔQ**: the mass-weighted distance between the two relaxed structures, in amu^½ Å;
- one-dimensional estimates of how strongly the excitation couples to the lattice. The relaxation
  energy is $E_{\text{rel}} = E_{\text{abs}} - \text{ZPL}$. Treating the energy along ΔQ as a
  parabola gives a phonon energy, a Huang–Rhys factor $S$, and a Debye–Waller factor DW, which is the
  share of the light emitted in the ZPL:
  $$
  \hbar\omega = \hbar\,\frac{\sqrt{2E_{\text{rel}}}}{\Delta Q},
  \qquad
  S = \frac{E_{\text{rel}}}{\hbar\omega},
  \qquad
  \text{DW} = e^{-S}
  $$
  This DW is a lower bound, because one coordinate collects the displacement of every phonon mode.

The promoted electron's band must still be localised in the excited state. If its participation
number is above `local_fraction` of the cell's atoms, the electron has left the defect, and the
excitation is marked `ionises`. (This check uses the participation number whatever `local_rule`
says.)

**What passes.** A charge state passes if one of its excitations passes. An excitation passes if its
ZPL is at least `excite_min` (0.4 eV), lies inside `excite_window` if you give one, keeps the electron
on the defect, and has a DW of at least `excite_min_dw` if you give that. A run that fails is
`unknown`, and counts as a pass, with a warning.

A defect with a passing charge state goes on to phase D with all its charge states, using their
relaxed ground states from batch 1. Every native defect goes on whatever its result, because E3's
Fermi level needs it. A native defect is one that only adds or removes host elements: vacancies,
antisites, self-interstitials and complexes of them. With `excite : false`, the lowest structure C6
kept of each charge state goes on to phase D as it is.

The thresholds are loose on purpose. These are PBE energies; in SiC and diamond, PBE's ΔSCF ZPLs come
out about 0.2 eV low. So C9 removes only what cannot be a colour centre (no triplet, no localised
excitation, a ZPL near zero, or an electron that leaves the defect), and leaves the ranking to the
calculations after it.

Test C9 on one defect before a full run, because CASTEP's ΔSCF must work on your build. Sb_Ca +
Vac_O in its −1 state is a good test: ADAQ found its ZPL at about 0.53 eV (0.54 eV with PBE and 0.53
eV with HSE). A run with constrained occupations can fail to converge; ADAQ had this for the P and As
versions of X_Ca + V_O. If it happens, try `deltascf_smearing : 0.01` or more `nextra_bands` in
`%block excite_overrides`.

#### C10: testing the screening cell (optional)

C10 (`validate : true`; off by default) tests the method rather than doing something the workflow
needs. It asks whether the screening cell, with its corrections, gives the same formation energies
and transition levels as much bigger cells. C3's defect hull compares candidates in the screening
cell, so the screening cell's errors are what C3 relies on. The production energies of phases D and E
come from the electronic cell instead.

For each defect in `validate_defects` (B1's ids, such as `d001 d002`; by default every defect C6
kept), in each charge state, C10 does the following.

1. **Runs.** It relaxes C6's lowest structure at the production settings (A1's cut-off and k-point
   spacing and `%block production_overrides`, atoms only, with `calculate_stress : true` and no
   `freeze_radius`, so the far field relaxes too). It does this in the screening cell and in the next
   `validate_sizes` (3) sizes of the ladder, carrying the relaxed displacements into each bigger cell.
   It also runs a single point of the pristine supercell in each size. The jobs are in
   `C_screen/jobs/validate/`, and the relaxed structures in `C_screen/structures/validate/`. A charge
   state that C6 left in a band is skipped, because it has no defect level to test.

2. **The reference.** In each size it works out
   $$
   E = E_D - E_{\text{host}} + E_{\text{corr}}
   $$
   which is the formation energy without its chemical-potential and Fermi-level terms. $E_D$ is the
   defect cell's energy, $E_{\text{host}}$ the pristine cell's, and $E_{\text{corr}}$ the charge
   correction (`charge_correction`) for that cell's shape. Fitting the line
   $$
   E(N) = E_\infty + \frac{b}{N}
   $$
   through the sizes above the screening cell, where $N$ is the number of atoms, gives $E_\infty$, the
   value for an isolated defect, and $b$, the size dependence the cells actually show. `fit worst` is
   the furthest any of those sizes lies from the line. If it is not small, the sizes are not yet on a
   $1/N$ line, and $E_\infty$ is uncertain; more or bigger sizes help. With only one size above the
   screening cell, $E_\infty$ is that size's $E$.

3. **Three estimates from the screening cell alone**, each compared with $E_\infty$:
   - *as is*: the screening cell's $E$, with only the charge correction;
   - *MACE c/N*: $E - c/N$, with $c$ from B2's line fit. This is one $c$ per arrangement, the same for
     every charge state, because MACE has no charge;
   - *stress*: $E$ minus the energy of the stress the fixed cell holds, $\tfrac12 V\,\sigma : S : \sigma$.
     Here $V$ is the cell's volume, $\sigma$ is the defect cell's stress tensor minus the pristine
     cell's in the same size (so that the basis set's Pulay stress cancels), and $S$ is the host's
     elastic compliance, from `%block elastic_constants`. Each charge state gets its own estimate,
     from its own stress. Without the block, this estimate is left out.

4. **The verdict.** C10 gives each estimate's error in every charge state, and in every transition
   level between them. A level $(q/q')$ moves by $(\text{error}(q') - \text{error}(q))/(q - q')$. A
   defect passes with an estimate if all its errors are within `validate_tol` (0.05 eV).

5. **Γ against k-points** (`validate_gamma : true`, the default). C10 also runs a Γ-only single point
   at the production cut-off of every structure it relaxed, and of the pristine cell in each size.
   The jobs are in `C_screen/jobs/validate_gamma/`. The table gives how far Γ-only sampling moves
   $E_D - E_{\text{host}}$ in each size. That is the error of the Γ-point screening, and of D2's
   Γ-point fallback.

`C_screen/summary.txt` has a table of every size (with $E - E_\infty$, the stress energy, MACE's $c/N$,
and the pressure relative to the pristine cell, which is positive when the defect pushes outwards).
It also gives each estimate's errors, with $b$, the stress $c$ (the stress energy times $N$ in the
screening cell) and MACE's $c$ side by side, then the verdicts and the Γ-only differences.

How to read the result: $b$ is what the two strain estimates try to predict. If the stress $c$
follows $b$ in every charge state and MACE's $c$ does not, the strain differs between charge states,
which a model without charge cannot see, and the stress estimate is the one to use. If neither
follows $b$, something other than strain still changes with size: a defect state that reaches its
images (a shallow level, or one close to a band edge), or charge that the point-charge correction
handles badly (no potential alignment, or a dielectric constant that differs with direction). The
stress energy covers only the cell's average strain. In a strongly anisotropic host, or for a defect
whose strain field differs with direction, the images also interact through their strain fields,
which the estimate leaves out; the test shows how much that matters.

C10 is costly, because its biggest cells are among the ladder's largest. Name two or three defects in
`validate_defects`, ideally ones whose charge states strain the lattice differently, and give
`%block runner_production` or `runner_validate` the cores and walltime for them. Before relying on
it, check that your CASTEP prints the stress tensor in a fixed-cell relaxation with
`calculate_stress : true`; C10 warns if it finds none, and leaves the stress estimate out. The
elastic constants should be your functional's own, because the stress comes from it. CaO's measured
constants (at 298 K) are C11 = 226, C12 = 62 and C44 = 81 GPa, and a GGA such as PBE usually gives
somewhat smaller ones.

### Phase D: the production runs

Phase D recalculates the defects that passed phase C, with the full production settings, in the
electronic cell.

| Label | Step | What it does | What it decides |
|---|---|---|---|
| D1 | `relaxations` | Relaxes every charge state of each defect that phase C passed on, and runs a single point of the pristine cell. | nothing |
| D2 | `zpl` | Calculates each excitation that C9 passed, at the production k-points where it can, and otherwise at Γ. | C9's verdicts again, with the same thresholds |

Both steps use the settings of `%block runner_production`, changed by `runner_relaxations` or
`runner_zpl`. A relaxation that runs out of walltime carries on from its `.check` file. A job that
fails is marked as failed and left out; fix the cause and use `--resubmit-failed`.

#### D1: the production relaxations

D1 relaxes every charge state of each defect that phase C passed on, starting from C9's relaxed
ground state. With `excite : false`, it starts from C6's lowest structure carried into the
electronic cell. The relaxations use the production settings: A1's cut-off and k-point spacing,
`%block production_overrides`, the charge state's charge, and its final spin from C9 (with
`spin_polarized : true`). A state with spin 0 runs without spin polarisation, unless
`%block production_overrides` sets `spin_polarized`. Only the atoms move: the cell keeps the host's
relaxed lattice. The relaxations run without symmetry, in `D_production/jobs/relaxations/`, and the
relaxed structures go to `D_production/structures/relaxations/`.

The single point of the pristine electronic cell gives $E_{\text{host}}$ and the band edges against
which D2 measures the levels.

All of a defect's charge states are in the same cell, so its transition levels compare like with
like. The cell folds the band edges onto Γ, so the production k-points add accuracy rather than a
different band structure.

`freeze_radius` is an untested idea for D1. It holds fixed every atom further than a given distance
from all of the defect's components. That cuts the number of geometry steps in large cells, but it
changes the relaxation energy. Compare it with a full relaxation on one defect before relying on it.

#### D2: the production excited states

For each excitation that C9 passed, D2 starts from D1's relaxed ground state and does three things.

1. **The ground state.** It runs a single point at the production settings that writes the band
   weights, and keeps its `.check` file. Like C9's runs, it uses `metals_method : dm` and
   `%block excite_overrides`. It finds the excitation again in the same spin channel, by finding the
   defect levels as C9 does. It then checks the band numbers. CASTEP's ΔSCF constraints name a band
   number and a spin channel, and use the same band number at every k-point. So at every k-point the
   same excitation must come out between the same two band numbers, and each of those two bands must
   spread by less than `band_spread_tol` (0.05 eV) across the k-points. C7 chose the electronic cell
   so that this would hold: the levels were flat there across a 2×2×2 grid.

2. **The Γ-point fallback.** Where the check fails, because a level disperses or crosses another
   band at some k-point, D2 runs a Γ-only single point at the production cut-off instead, in
   `D_production/jobs/zpl_gs_gamma/`. At Γ the band numbers are unambiguous. The table says which
   excitations fell back, and why.

3. **The excited state.** It runs the ΔSCF from whichever single point it has, in
   `D_production/jobs/zpl/`, and relaxes it. It reports the ZPL, $E_{\text{abs}}$, ΔQ, the
   one-dimensional $S$ and DW, and whether the electron stayed on the defect, with C9's verdicts and
   thresholds. The relaxed excited structures go to `D_production/structures/zpl/`, for phase F.

These are still PBE energies. The plan is to characterise the finalists from phase F afterwards with
better methods, such as many-body perturbation theory, or a hybrid-functional ΔSCF in a code that
supports it. CASTEP's ΔSCF does not support hybrid functionals.

### Phase E: thermodynamics

| Label | Step | What it does | It stops if |
|---|---|---|---|
| E1.1 | `phases` | Relaxes the competing phases of the host and of the dopants in D1's defects, at the production settings. | a phase doesn't finish |
| E1.2 | `limits` | Works out the chemical-potential limits, or takes yours from `%block chemical_potentials`. | a pure element of the host is missing, a dopant has no phase, or the host is above the hull |
| E2 | `corrections` | Works out the charge corrections in the electronic cell. | |
| E3 | `formation` | Works out formation energies, transition levels and Fermi levels, and draws `formation.png`. | |
| E4 | `interest` | Chooses the excitations that go on to phase F. | |

E1.1's jobs are the phase's only CASTEP jobs. They are small bulk cells, and use the settings of
`%block runner_host` and `runner_phases`. The rest of the phase takes seconds.

#### E1.1: the competing phases at the production settings

E1.1 calculates the competing phases again, now at the production settings, for the formation
energies. It runs every phase made of the host's elements, except one of the host's own composition,
because A2.1's host is that phase. It also runs every phase containing a dopant that has a defect in
D1. It takes all the phases that `%block phases` or doped gives, rather than only the lowest of each
composition. They relax as in A3.1: solids at the production k-point spacing (or their own
`kspacing=`), molecules in their boxes. Give a metal a smearing width on its line, such as
`smearing_width=0.1`. The jobs are in `E_thermo/jobs/phases/`. With `%block chemical_potentials`,
nothing runs.

#### E1.2: the chemical-potential limits

E1.2 builds a phase diagram, with pymatgen, from the host (A2.1's energy) and the phases made of its
own elements. It needs a phase of each pure element, and stops if the host lies above the hull. Each
corner of the host's stability region is a limit, named after the phases that meet there, such as
`CaO-Ca` and `CaO-O2`.

Each dopant X of D1's defects then gets, at every limit, the highest chemical potential its phases
allow:

$$
\mu_X = \min_{P \ni X} \frac{E_P - \sum_{i \neq X} n_i \mu_i}{n_X}
$$

where the minimum runs over the phases $P$ that contain X, $E_P$ is the energy of phase $P$ per
formula unit, $n_i$ is the number of atoms of element $i$ in it, and $\mu_i$ are the host elements'
chemical potentials at that limit. The phase that sets $\mu_X$ is recorded.

`summary.txt` shows the limits as differences from the pure elements' energies. `results.json` holds
the absolute values on CASTEP's energy scale, which E3 uses. With `%block chemical_potentials`, E1.2
records your values instead, which must be absolute energies per atom on the energy scale of your
production runs.

#### E2: the charge corrections

E2 works out, for each charge state that reached phase D, the image-charge correction in the
electronic cell, with ε₀ from A2.3. `charge_correction` chooses the scheme: `lz` (Lany–Zunger, the
default), `mp` (first-order Makov–Payne) or `none`. There is no potential alignment.

#### E3: formation energies, transition levels and Fermi levels

For each defect and charge state $q$, E3 works out the formation energy at every chemical-potential
limit:

$$
E_f(q, E_F) = E_D - E_{\text{host}} - \sum_i n_i \mu_i + q\,(E_{\text{VBM}} + E_F) + E_{\text{corr}}
$$

where $E_D$ is the defect's production energy (D1), $E_{\text{host}}$ the pristine electronic cell's
energy (D1), $n_i$ the number of atoms of element $i$ added (negative if removed), $\mu_i$ its
chemical potential (E1.2), $E_{\text{VBM}}$ the valence band maximum (A2.2), $E_F$ the Fermi level
measured from the VBM, and $E_{\text{corr}}$ the charge correction (E2).

The transition levels are the Fermi levels at which a defect's lowest-energy charge state changes,
between the VBM and the top of the gap (`gap` if you set it, otherwise A2.2's). `formation.png` plots
each defect's lowest charge state against $E_F$, with one panel per limit.

**The self-consistent Fermi level.** With `fermi_temperature`, E3 also finds the Fermi level at
which all the charges balance, at each limit. It does this separately for each *set of dopants*,
because a crystal doped with Sb alone contains none of Bi's defects. So there is a Fermi level for
the native defects alone (`native`), one for each dopant with the native defects (`Sb`, `Bi`), and
one for each mixture of dopants that a single defect brings in together (`Bi+Sb`, for a pair that
contains both, with every defect of either dopant). Each is the Fermi level at which the charges of
that set's defects, the free electrons and the free holes add up to zero. The defect concentrations
come from the formation energies, the number of sites, the orientations and the degeneracy of the
final spin; the carriers come from A2.2's band energies.

With `quench_temperature` as well, each defect's total concentration is frozen at
`fermi_temperature` and then shared out again between its charge states at the lower temperature.

Only the defects that reached phase D take part. Every native defect on the hull takes part, because
C9 lets them all through.

C3's defect hull already compares like with like: arrangements with the same change of atoms. So
Sb's and Bi's defects are never on one hull, and a pair containing both is compared only with other
arrangements of that pair.

#### E4: choosing the excitations for phase F

An excitation goes on to phase F if it passed D2, and if its charge state is the defect's lowest for
some Fermi level inside the gap. An excitation of a charge state that never forms cannot be seen.

E4's table also says, for each excitation, whether the self-consistent Fermi level of its defect's
own dopant set (from E3) falls in that range at each limit. It lists the defect's deep levels, those
more than `deep_level_margin` from both band edges, and the band states that C9 left pending, to be
characterised later with a hybrid functional.

### Phase F: the luminescence lineshapes

For each excitation that E4 sends on, phase F calculates the luminescence lineshape at the production
settings (at Γ, where D2 used Γ). F1 always runs, in the one-dimensional configuration-coordinate
model. F2 (`lineshape : true`) calculates the lineshape from all of the defect's phonons.

Both use the equal-mode approximation, which assumes the excited state vibrates as the ground state
does, and the generating-function method of Alkauskas et al. (New J. Phys. 16, 073026, 2014), at
`lineshape_temperature` as in Razinkovas et al. (Phys. Rev. B 104, 045303, 2021).

| Label | Step | What it does |
|---|---|---|
| F1 | `ccd` | Runs ground-state and excited-state single points along the line between the two relaxed structures, fits parabolas, and gives the one-dimensional lineshape. |
| F2 | `lineshape` | Optional. Trains a PBE model of each defect, calculates its phonons in a big cell, and gives the multi-mode lineshape. |

Their CASTEP jobs use `%block runner_production`, changed by `runner_ccd` or `runner_lineshape`.
F2's trainings and phonon calculations are model jobs (`model_jobscript`).

#### F1: the configuration-coordinate diagram

F1 builds structures along the straight line between the relaxed ground state $R_g$ (from D1) and
the relaxed excited state $R_e$ (from D2):

$$
R(x) = R_g + x\,(R_e - R_g)
$$

at each value $x$ in `ccd_points` (by default −0.4 to 1.4 in steps of 0.2). The point $x = 0$ is the
relaxed ground state and $x = 1$ the relaxed excited state, and the configuration coordinate is
$Q = x\,\Delta Q$. At each point F1 runs a ground-state single point, keeping its `.check` file, and
then from it a ΔSCF single point of the same excitation, at D2's settings. The jobs are in
`F_lineshape/jobs/ccd_gs/` and `ccd_ex/`.

A parabola $E = cQ^2$ fitted through each state's points near its own minimum (within 0.6 ΔQ) gives
that state's phonon energy and Huang–Rhys factor in the one-dimensional model:

$$
\hbar\omega = \hbar\sqrt{2c},
\qquad
S = \frac{\omega\,\Delta Q^2}{2\hbar}
$$

The misfit column says how far those points are from the parabola, which shows how anharmonic the
state is. F1 also gives the ZPL, $E_e(1) - E_g(0)$, which should match D2's; the vertical absorption,
$E_e(0) - E_g(0)$; and the vertical emission, $E_e(1) - E_g(1)$. Here $E_g(x)$ and $E_e(x)$ are the
ground-state and excited-state energies at the point $x$.

The one-dimensional luminescence lineshape uses the ground state's mode ($\hbar\omega_g$, $S_g$).
Each phonon line is broadened by a Gaussian of width `lineshape_sigma` (6 meV), and the ZPL by a
Lorentzian of half-width `lineshape_gamma` (2 meV). DW is $e^{-S_g}$ at 0 K, and F1 also gives its
value at the lineshape temperature. The files are in `F_lineshape/ccd/`: `<excitation>_ccd.dat`
holds $x$, $Q$ and both energies, and `_pl_1d.dat` and `_ccd.png` hold the diagram and the lineshape.

The one-dimensional model puts the displacement of every phonon mode into one effective mode. So it
overestimates $S$, and underestimates DW, when many modes take part; F2 does this properly. F1 is
cheap (about 20 single points per excitation), and it shows directly whether both states are
harmonic and alike ($\hbar\omega_g$ against $\hbar\omega_e$), which the equal-mode approximation
assumes.

#### F2: the lineshape from all the phonons

F2 (`lineshape : true`) works in five stages.

1. **Training data** (`F_lineshape/jobs/lineshape_data/`). F2 makes `lineshape_displacements` (30)
   copies of each charge state's D1 ground state with every atom displaced at random (normally
   distributed, with a standard deviation of `lineshape_amplitude`, 0.02 Å, in each direction), and
   `lineshape_host` (5) such copies of the pristine electronic cell. It runs single points of them at
   the production settings. Each copy's displacements depend only on its name, so a rerun reuses the
   jobs.

2. **A model of each defect** (`F_lineshape/model/<defect>/`). F2 trains a PBE MACE model of each
   defect on those single points, on every geometry step of D1's relaxations of all its charge
   states, and on the pristine copies. A fifth of the data is kept for testing. `mace_run_train`
   (`model_command`) trains it from scratch, with one `pbe` head and the total charge as a
   categorical embedding (21 classes from −10), so that one model covers every charge state. Its
   reference energies are fitted to its data. The model's settings are `model_r_max`,
   `model_channels`, `model_max_L`, `model_batch`, `model_epochs`, `model_device` and
   `model_train_args`. The training command is in the folder's `train.sh`, and with
   `model_jobscript` it runs as a job, best on a GPU.

3. **Phonons** (`F_lineshape/phonons/<excitation>/`, a model job). F2 carries the ground state into a
   big cell, the smallest whose images are at least `lineshape_length` (30 Å) apart (or the
   electronic cell, if that is bigger already), and relaxes it with the model. It works out the force
   constants by central finite differences, moving each atom by ±`lineshape_delta` (0.01 Å) in each
   direction, which takes 6N force evaluations for N atoms. It saves them every five minutes, so a
   job stopped at its time limit carries on. Diagonalising the dynamical matrix gives each mode $k$'s
   energy $\hbar\omega_k$, and how many atoms take part in it.

4. **The coupling of each mode to the excitation.** With `lineshape_method : forces` (the default,
   following Razinkovas et al.), F2 uses ΔF, the excited state's forces at the ground state's
   structure (from the first step of D2's ΔSCF) minus the ground state's forces there. ΔF is
   localised, so it carries over cleanly into the big cell: it is copied onto the same atoms out to
   just under half the electronic cell's image distance, and set to zero further out. Each mode's
   displacement is then
   $$
   \Delta Q_k = \frac{\mathbf{e}_k \cdot M^{-1/2}\,\Delta\mathbf{F}}{\omega_k^2}
   $$
   where $\mathbf{e}_k$ is the mode's eigenvector and $M$ the diagonal matrix of atomic masses. With
   `lineshape_method : displacements`, F2 uses instead ΔR, the displacement between D2's relaxed
   excited state and D1's ground state, cut off at the electronic cell's edge (Alkauskas et al. 2014):
   $$
   \Delta Q_k = \mathbf{e}_k \cdot M^{1/2}\,\Delta\mathbf{R}
   $$
   Either way, each mode's partial Huang–Rhys factor and the spectral function are
   $$
   S_k = \frac{\omega_k\,\Delta Q_k^2}{2\hbar},
   \qquad
   S(\hbar\omega) = \sum_k S_k\, g(\hbar\omega - \hbar\omega_k)
   $$
   where $g$ is a Gaussian of width `lineshape_sigma`.

5. **The lineshape.** F2 forms the generating function
   $$
   G(t) = \exp\left( \int S(\hbar\omega)\left[(n+1)\left(e^{-i\omega t} - 1\right) + n\left(e^{i\omega t} - 1\right)\right] d\omega \right)
   $$
   where $n$ is the Bose occupation of each mode at `lineshape_temperature`. Its Fourier transform,
   $A$, with the ZPL's Lorentzian (`lineshape_gamma`) added, gives the spectrum of the emitted photons,
   $L(E) \propto E^3 A(\text{ZPL} - E)$.

F2's table gives $S$, $\hbar\omega_{\text{eff}}$ (the $S$-weighted mean phonon energy), DW at 0 K
and at the lineshape temperature, the ΔQ the phonons imply (compared with D2's), the model's test
error, and its imaginary modes. An imaginary mode means the model's relaxed structure is not a true
minimum; it is left out, with a warning. The files are in `F_lineshape/lineshape/`:
`<excitation>_S.dat` holds the spectral function, and `_pl.dat` and `_lineshape.png` hold the
lineshape, shown with F1's one-dimensional lineshape for comparison.

A 30 Å cell of CaO holds about 1,900 atoms, which means about 11,500 model force evaluations:
minutes on a GPU and hours on a CPU node. The model gives the force constants of the whole cell.
Embedding a smaller cell's force constants in the bulk's, as Razinkovas et al. do, would reach larger
cells, and is not done here.

---

## Settings reference

This section lists every keyword of the project's two files. The keywords are grouped by the phase
that uses them. The keywords that belong in `NAME.run` say so; all the others go in
`NAME.parameters`.

### How to write settings

Each line is `keyword : value`. An equals sign or a space also works instead of the colon. Keywords
can be in any case, and each may appear only once, in one of the two files. `#` or `!` starts a
comment. File names are relative to the folder that holds the project's files.

- **Numbers** can be followed by the unit shown in the Default column: `eV`, `ang` (or `A`) for
  ångström, `1/ang`, `eV/atom`, `eV/ang` or `K`. The unit is checked, not converted, so give the
  value in that unit.
- **Lists** (marked *list*) go on one line, separated by spaces or commas, or in a block with any
  number of values per line (`%block distortions` ... `%endblock distortions`).
- **Switches** take `true` or `false` (or `yes` and `no`, or `on` and `off`). The keyword on its own
  means `true`.
- **Blocks** of CASTEP settings (`screen_overrides`, `excite_overrides` and `production_overrides`)
  hold `keyword : value` lines for the `.param` file. The other blocks hold the rows described below.

### What happens when you change a setting

The Steps column lists the steps that use a keyword. If you change the keyword, those steps run
again the next time you run `dwf.py`. The steps after them run again only if their results change.
CASTEP jobs whose inputs have not changed are reused, not repeated.

### General

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `host_cell` | required | A1, A2.1 | The host crystal, normally its primitive cell (a conventional cell also works). A2.1 relaxes it. Everything in the file apart from the structure and k-points is copied into every job's `.cell`, such as `species_pot` and `symmetry_generate`. Defect cells lose the symmetry keywords. List the dopants in `species_pot` too, or leave the block out to use CASTEP's default on-the-fly potentials for every element. |
| `param` | required | A1 | The production CASTEP settings: functional, SCF and geometry settings, smearing and so on. A1 writes `production.param` from it, with the converged cut-off and without `charge` or `spin`, and every later job starts from that file. The workflow sets `task` itself, and sets `charge`, `spin`, `spin_polarized` and the k-points for each job. |
| `transform` | none | B2, B3, C8 | A supercell shape, as nine integers, row by row. Each row is a supercell vector written in terms of the primitive vectors, and the determinant must be positive. With it, each size of the ladder is n copies of this shape, with the smallest n that reaches the length, and `supercell : n` means n copies. For example, the right matrix turns an FCC primitive cell into cubic cells of 8n³ atoms, which fold rock salt's X point onto Γ. Without it, each size is the most compact cell doped can find. |
| `energy` | `auto` | every CASTEP step | Which CASTEP energy every step reads: `final` (the final energy), `free` (the free energy, E − TS), `0K` (the estimate at 0 K), or `auto` (the 0 K estimate when CASTEP prints one, otherwise the final energy). They differ only when smearing is used. |
| `name` | the files' name | | The project's name. It sets the default work directory, `dwf_<name>`, and titles the E3 plot. |
| `workdir` | `dwf_<name>` | | In `NAME.run`. The work directory, relative to the project's files. |

### MACE

The MACE foundation model (`mace_model`) has no notion of charge or spin. The workflow uses it to
prepare structures (B2 and C1) and to search for distortions (C4). CASTEP then relaxes the minima it
finds in every charge state; MACE never ranks charge states. F2's own model of each defect, which
does know the charge, is set up under [F: lineshapes](#f-lineshapes).

`mace`, `mace_model`, `mace_fmax`, `mace_steps` and `mace_rattle` go in `NAME.parameters`. The rest,
which say how the MACE jobs run, go in `NAME.run`. B2, C1 and C4 share those job settings, unless a
step's own block changes some of them: `%block runner_scan` for B2, `%block runner_prerelax` for C1
and `%block runner_distort` for C4.

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `mace` | `true` | B2, B3, C1, C4 | Uses MACE for the scan of every candidate (B2), the removal of high-energy arrangements (B3), the pre-relaxation of the candidates (C1) and the search for distortions (C4). With `false`, B2 only builds the ladder of sizes, B3 uses `screen_min_image` or `supercell`, C1 builds unrelaxed structures, `configuration_margin` does nothing, and C5 relaxes every distortion with CASTEP. |
| `mace_model` | `medium-mpa-0` | B2, C1, C4 | The model: the name of a `mace_mp` foundation model, or a model file of your own. Changing it makes B2, C1 and C4 run again. Their relaxations are stored per model, so going back to an earlier model reuses them. |
| `mace_fmax` | `0.05 eV/ang` | B2, C1, C4 | A MACE relaxation stops when the largest force is below this... |
| `mace_steps` | `500` | B2, C1, C4 | ...or after this many optimiser (LBFGS) steps. |
| `mace_rattle` | `0.02 ang` | B2, C1 | The standard deviation of the small random moves made to the atoms within 4 Å of the defect before each relaxation, so that a defect on a symmetric site is not held there by symmetry. The moves are the same every time, and the relaxation energy is still measured from the ideal structure. `0` turns them off. A new value makes B2's and C1's relaxations run again. C4's distortions use ShakeNBreak's own rattle. |
| `mace_device` | `cpu` | | In `NAME.run`. Where MACE runs: `cpu`, or `cuda` on a GPU. It is also the default for F2's models (`model_device`). |
| `mace_threads` | `8` | | In `NAME.run`. Torch threads per relaxation. |
| `mace_jobscript` | none | | In `NAME.run`. A Slurm template, as a file or as `%block mace_jobscript`, for running the MACE relaxations as jobs on compute nodes ([details](#the-mace-job-template)). Without it, they run on the machine where `dwf.py` runs. |
| `mace_pack` | `cores_per_node` / `mace_threads` | | In `NAME.run`. How many relaxations run side by side in one MACE job: by default 36 on Cirrus or 16 on ARCHER2, with 8 threads each. |
| `mace_max_jobs` | `4` | | In `NAME.run`. The most MACE jobs one step may have queued or running at once. The relaxations are shared out between them, biggest first, and whatever a job leaves unfinished goes into the next jobs as places come free. Give the jobs enough time for their share (`max_walltime` in the step's block), because a round that runs out of time leaves most of its relaxations to the next round. |
| `mace_python` | the Python running `dwf.py` | | In `NAME.run`. The Python that the MACE jobs run, which must have mace-torch. On Cirrus and ARCHER2 it must be on `/work`. A linked folder in its path is followed, so the jobs get the `/work` path. |
| `%block runner_scan` | none | B2 | In `NAME.run`. B2's own settings for its MACE jobs, on top of those above. It can hold `mace_jobscript`, `mace_pack`, `mace_max_jobs`, `mace_threads`, `mace_python`, `mace_device` and `max_walltime` (which becomes each job's `--time`; without it, the template's time is used). B2 relaxes every candidate in every size it fits, thousands of relaxations in a big screen, so this block usually asks for more, such as `mace_max_jobs : 40` with `max_walltime : 12:00:00`. Its `mace_pack` times `mace_threads` must fit on one node. |
| `%block runner_prerelax` | none | C1 | In `NAME.run`. The same, for the MACE relaxations C1 runs itself. These are all of them when the screening cell is not one of B2's sizes. |
| `%block runner_distort` | none | C4 | In `NAME.run`. The same, for C4's relaxations: every survivor's distortions, in all its charge states, in the screening cell. These are fewer than B2's. |

### A: the host

Details: [Phase A](#phase-a-the-host).

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `converge` | `true` | A1 | Converges the k-point grid, then the cut-off. With `false`, A1 runs nothing: `production.param` is your `.param` without `charge` or `spin`, and the k-point spacing is `kspacing`, or else the spacing of the host `.cell`'s grid. |
| `converge_cutoffs` | `300 400 500 600 700 800 eV` (*list*) | A1 | The cut-offs tried after the k-point scan, each as a single point of the host on the converged grid (or on the grid `kspacing` gives). |
| `converge_kgrid_min`, `converge_kgrid_max`, `converge_kgrid_step` | `4`, `12`, `2` | A1 | The Monkhorst–Pack grids of the primitive cell tried first, from the minimum to the maximum in steps of the step. One number each gives n × n × n grids. Three each give a non-cubic grid, one number per reciprocal-lattice direction, such as `4 4 2`, `12 12 6` and `2 2 1`. A step of 0 keeps a direction fixed (for example 1 for a slab), and every direction that changes must take the same number of steps. Not used with `kspacing`. |
| `converge_kcutoff` | the lowest of `converge_cutoffs` | A1 | The cheap cut-off of the k-point scan. The k-point convergence barely depends on the cut-off, so a low one is enough. |
| `converge_tol` | `0.001 eV/atom` | A1 | A1 takes the lowest cut-off, and the coarsest grid, whose energy per atom is within this of the finest value's, with every finer value within it too. If only the finest value is, A1 stops and asks for more cut-offs or a higher `converge_kgrid_max`. The finished single points are reused. |
| `kspacing` | from A1 | A1 | The production k-point spacing, in 1/Å, as CASTEP's `kpoints_mp_spacing`. Every job without its own grid uses it. Setting it skips A1's k-point scan; the cut-off is still converged. |
| `bands_kspacing` | half the production spacing | A2.2 | The spacing of the Γ-centred grid on which A2.2 finds the VBM, CBM and gap. Make it smaller if the band edges may lie between grid points. |
| `dielectric` | from A2.3 | A2.3 | The static dielectric constant ε₀ (electronic plus ionic), which every charge correction uses (C3, C10 and E2). Setting it skips the DFPT calculation. |
| `dielectric_inf` | none | A2.3 | The optical dielectric constant ε∞, recorded beside `dielectric`. The corrections don't use it. |
| `dielectric_task` | `phonon+efield` | A2.3 | The CASTEP task of the DFPT calculation, at q = Γ. It must give the static (DC) permittivity. With `efield`, which gives only ε∞, A2.3 stops. |
| `dielectric_param` | none | A2.3 | A `.param` file for the DFPT calculation, used instead of `production.param`. CASTEP's DFPT needs norm-conserving potentials, fixed occupancies and no spin polarisation, so put those in the file, with a cut-off suited to norm-conserving potentials. Without it, the production settings are used with `fix_occupancy : true` and `spin_polarized : false`. |
| `dielectric_cell` | none | A2.3 | A `.cell` file whose `species_pot` and other settings the DFPT calculation uses instead of the host `.cell`'s, for example `NCP` for CASTEP's norm-conserving library. Its structure is ignored, because the calculation uses the relaxed host. A2.3 warns before submitting if the potentials don't look norm-conserving. |
| `%block phases` | none | A3.1, E1.1 | The competing phases, one per line: `name  structure-file  [options]` ([details](#competing-phase-structure-files)). A3.1 runs the pure elements of the host and the dopants from this list, at the screening settings. E1.1 runs the host's phases and those of the dopants that reach phase D, compounds included, at the production settings. A phase of the host's own composition is left out, because A2.1's host is that phase. A3.2 and E1.2 need a phase of each pure element of the host. |
| `phases_from` | `none` | A3.1, E1.1 | `doped`: when there is no `%block phases`, take the competing phases from the Materials Project through doped. This needs doped and `mp_api_key`. The phases doped chooses are kept in `A_host/phases_doped.json` for later runs. |
| `mp_api_key` | none | | Your Materials Project API key, for `phases_from : doped`: the 32 characters on your dashboard, without quotes. Given here, it is used instead of doped's own setting (`PMG_MAPI_KEY` in `~/.pmgrc.yaml`). It needs doped 3 and pymatgen 2026.9.23 or later, and so Python 3.11 or later. doped 3.0 also needs `mp-api` and `emmet-core`; 3.1 and later need nothing more. |
| `phases_e_above_hull` | `0.05 eV/atom` | A3.1, E1.1 | With `phases_from : doped`, the Materials Project entries up to this far above the hull are taken. A3.1 runs only the lowest polymorph of each element, and E1.1 runs every one. |
| `phases_max_steps` | `100` | A3.1, E1.1 | The number of geometry steps (`geom_max_iter`) each competing phase may take. CASTEP's own default of 30 can be too few for a soft metal's cell. It applies to E1.1's relaxations, A3.1's molecules, and A3.1's solids with `ref_relax : positions` or `cell`. A `geom_max_iter=` on a `%block phases` line wins for that phase. |
| `ref_relax` | `none` | A3.1 | How A3.1 runs the host and the pure elements. `none` runs single points of the structures as given (doped's are the Materials Project's, already relaxed with PBE). `positions` relaxes the atoms in the given cell. `cell` relaxes the lattice too; at a low `screen_cutoff`, the Pulay stress can make a soft metal's cell run away. Molecules always relax in their boxes. |
| `ref_kspacing_factor` | `1` | A3.1 | A3.1's k-point spacing as a multiple of A1's, or of a phase's own `kspacing=`. A factor of 2 gives half the k-points in each direction, an eighth in all. C3's cuts need these energies only to tens of meV per atom. The table gives every phase's grid. |
| `ref_polymorph_window` | `0.02 eV/atom` | A3.1 | Of an element's polymorphs from doped within this of the lowest, A3.1 runs the one with the fewest atoms in its primitive cell. `0` takes the lowest. This moves the element's reference energy by at most this much. |
| `phases_molecule_box` | `15 ang` | A3.1, E1.1 | The side of the box in which each of doped's molecules (H₂, N₂, O₂, F₂ and Cl₂) relaxes. doped's own box is 30 Å, which has eight times the volume and so costs about eight times as much. The box is made very slightly uneven (15.01 × 15 × 14.99 Å), with the molecule centred. `30 ang` keeps doped's structures as they are. A box that leaves less than 5 Å between a molecule and its images is refused. Molecules from `%block phases` keep their files' boxes. |
| `%block chemical_potentials` | none | E1.1, E1.2 | The production chemical-potential limits themselves, one per line: `name  El=value ...`, in absolute eV per atom on the energy scale of your production runs, for every element of the host and the dopants. E1.1 then runs nothing, and E1.2 records these values. They are not on the screening settings' energy scale, so A3.1 still runs `%block phases` or doped's phases, if given. |

### B: candidates and the screening cell

Details: [Phase B](#phase-b-the-candidates-and-the-screening-cell).

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `dopants` | none (*list*) | A3.1, A3.2, B1, E1.1, E1.2 | The dopant elements. B1 puts each one on every inequivalent host site, and on the interstitial sites if `interstitials` asks. A3 puts each at its pure element for C3, and E1 limits their chemical potentials with their compounds. C4 guesses their oxidation states. |
| `%block defects` | none | B1 | Your own list of defects, one per line, with components joined by `+`. `Sb_Ca` is Sb on a Ca site, `Vac_O` an O vacancy, `Vac_O:2` a vacancy on the second O site of the primitive cell, and `Sb_Ca@2` gives the Sb a starting spin of 2. Each later component goes on its nearest site of that kind to the first. With `all` on a pair's line, every arrangement up to `pair_max_distance` becomes a candidate. `q=-1`, or `q=+1,0`, gives that line's charge states, used instead of `screen_charges`. With this block, nothing is generated. |
| `vacancies` | `true` | B1 | Makes a vacancy on each inequivalent host site. |
| `antisites` | `false` | B1 | Puts each other host element on each inequivalent host site. |
| `interstitials` | `none` | B1 | `dopants` puts the dopants on each Voronoi interstitial site (with pymatgen-analysis-defects). `all` puts every element there. |
| `pairs` | `true` | B1 | Pairs a dopant defect with a native one, in every symmetry-distinct arrangement up to `pair_max_distance` apart. Two interstitials are never paired. |
| `native_pairs` | `false` | B1 | Also pairs two native defects. |
| `dopant_pairs` | `false` | B1 | Also pairs two dopant defects. `true` pairs any two, such as Sb_Ca + N_O as well as Sb_Ca + Sb_O. `same` pairs only two defects of the same dopant, so that each dopant meets the host on its own. |
| `pair_max_distance` | `5.0 ang` | B1 | The largest separation of the pairs, whether generated or from `all`. A pair further apart than half a cell's image distance doesn't fit in that cell: B2 skips that size, and C1 leaves the pair out if it is the screening cell. |
| `scan` | `true` | B2 | Scans every candidate with MACE in every size. It also needs `mace : true`. With `false`, B2 only builds the ladder of sizes. |
| `scan_lengths` | `8 10 12 14 16 18 20 ang` (*list*) | B2, B3, C7, C8, C10 | The ladder of supercell sizes, as image distances. For each length, the size is the most compact supercell whose periodic images are all at least that far apart (or n copies of `transform`). B2 scans every size, B3 chooses the screening cell from them (going beyond the largest only for a cell that folds the band edges), C7 and C8 choose the electronic cell from them, and C10's sizes are the ones above the screening cell. With the line test, a candidate can converge at the fourth-largest size at most, and a pair can only be tested if it fits that size: B2 warns if `pair_max_distance` is too large for the ladder. |
| `scan_test` | `line` | B2 | How B2 decides that a candidate has converged. `line`: the smallest size from which its relaxation energy follows $R_\infty - c/N$, with that size and at least three bigger ones within `scan_tol` of the line, and with the line neither falling by more than `scan_tol` nor reaching $R_\infty$ below −`scan_tol`. `flat`: the smallest size whose relaxation energy is within `scan_tol` of every bigger size's, with the atoms at the cell's edge moving less than `scan_edge_tol`. |
| `scan_tol` | `0.02 eV` | B2 | With the line test, the most any size's relaxation energy may lie off the line. With the flat test, the most a size's relaxation energy may differ from every bigger size's. |
| `scan_edge_tol` | `0.05 ang` | B2 | For the flat test only: the most the atoms at the cell's edge (further than 35 % of the image distance from the defect) may move, for a size to count as converged. |
| `scan_unconverged` | `drop` | B3 | What B3 does with a candidate B2 did not converge, either because it had too few sizes or because it still failed after re-seeding. `drop` leaves it out of C1, and it is not counted for `screen_coverage`. `largest` screens it, and counts it as needing the largest size. Not used with `supercell`. |
| `screen_min_image` | none | B3 | A floor, in Å, for the screening cell's image distance. `0` means no floor. |
| `screen_coverage` | `0.95` | B3 | The share of the candidates to be screened whose converged size the screening cell must reach. B3 takes the smallest size of the ladder that reaches it and folds every band-edge valley onto Γ (and is at least `screen_min_image`). The other candidates are screened in it all the same, and `summary.txt` shows what they miss. `1` sizes the cell for every candidate. It must be above 0 and at most 1. |
| `supercell` | none | B3 | Fixes the screening cell yourself: a length (`supercell : 14 ang`, giving the most compact cell for it) or n copies of `transform` (`supercell : 3`). B2's scan is then only reported. |

### C: screening, ground states and excited states

Details: [Phase C](#phase-c-the-screening-ground-states-and-excited-states).

The screening runs are cheap on purpose: Γ point only, possibly a lower cut-off, and few geometry
steps. Their energies are used to rank candidates; phase D recalculates the survivors properly. The
screening settings (`screen_cutoff`, `screen_max_steps`, `%block screen_overrides` and
`level_margin`) also apply to C3's single points, C5, C6, C7 and C9. `screen_cutoff` and
`%block screen_overrides` also apply to A3.1's reference phases, so that all these energies are on
one scale.

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `configuration_margin` | none | B3 (C1 without B2's scan) | Before any CASTEP run, and before B3 chooses the screening cell, removes the arrangements whose MACE energy is more than this above the lowest arrangement of their composition group, for example `1.0 eV`. The arrangements are compared in the biggest size B2 relaxed them all in. The screening cell is then sized for the rest. Without B2's scan, C1 makes the cut in the screening cell. It is off unless given, and needs `mace : true`. MACE has no charge or spin, so keep it generous. |
| `screen_charges` | `-1 0 1` (*list*) | C2 | The charge states every candidate is screened in, except one with its own `q=` in `%block defects`. |
| `screen_levelless` | `all` | C2 | `neutral` screens every candidate's neutral state first, and a level-less candidate in nothing else, because C3 would turn down its charged states ([details](#screening-only-the-neutral-state-first-screen_levelless--neutral)). Native defects and candidates with their own `q=` get all their charge states. It needs `distort_charges : relevant` and 0 in `screen_charges`. `all` screens every candidate in every charge state of `screen_charges`. |
| `screen_spins` | `triplet` | C2 | The starting spin, in unpaired electrons. `triplet` runs once from 2, or from 1 (a doublet) when the number of electrons is odd. `low` runs once from the lowest spin the electron count allows (0 or 1). `both` runs from that spin and from that spin plus 2. It is only a starting value; the results keep the final spin. |
| `screen_cutoff` | the production cut-off | A3.1, C2, C3, C5, C6, C7, C9 | The cut-off of the screening runs and of A3.1's reference phases, so that their energies are on one scale. |
| `screen_max_steps` | `50` | C2, C5, C6, C9 | The number of geometry steps (`geom_max_iter`) a screening relaxation may take. A run that reaches it is logged as failed, but keeps its last energy, marked as not converged. |
| `%block screen_overrides` | none | A3.1, C2, C3, C5, C6, C7, C9 | Any other `.param` keywords for the screening runs and A3.1's phases, for example a looser `elec_energy_tol`, or `fine_gmax : 35 1/ang` for hard ultrasoft potentials at a low `screen_cutoff`. Use `fine_gmax` only with `ref_relax : cell`, because it costs a lot of memory in the screening cells. C2's runs and C3's band-state single points default to `write_checkpoint : none`, `write_cst_esp : false` and `finite_basis_corr : 0`; set those here to change them. |
| `level_margin` | `0.1 eV` | C2, C3, C5, C6, C9 | How far inside the host's band edges an eigenvalue must lie to count as a level in the gap. The band edges come from the pristine cell at the same settings. An eigenvalue closer to an edge, or past it, is in a band, and at least half an electron or hole there makes the run a band state. The eigenvalues are not aligned to the host's, so raise this if a defect cell's band edges sit visibly away from the host's. |
| `hull_margin` | `0.2 eV` | C3 | Keeps an arrangement if its lowest formation energy comes within this of its composition group's lowest somewhere in the gap. It allows for the errors of the screening settings. |
| `site_margin` | `0.5 eV` | C3 | Keeps a defect with dopant atoms if its formation energy comes within this of the lowest of the defects with the same dopant atoms, somewhere in the host's stability region and the gap. The dopant's chemical potential cancels between them. Each set keeps at least its lowest defect. It needs A3's phases, and native defects are not compared this way. |
| `require_gap_states` | `none` | C3 | Keeps only defects with `occupied` gap levels, `empty` ones, or `both` (an occupied and an empty level in the same spin channel, which allows an internal transition), in a stable charge state. A defect that fails but has a band state that C3 carries on is kept as pending. |
| `require_spin` | none | C3 | Keeps only defects with this final spin (in unpaired electrons, within 0.25) in a stable charge state, for example `2` for a triplet. A defect that fails but has a band state that C3 carries on is kept as pending. |
| `require_bound` | `false` | C3 | Keeps only pairs that are bound against their components somewhere in the gap: the components' formation energies add up to more than the pair's. The components must be candidates too. A pair that fails but has a band state that C3 carries on is kept as pending. |
| `distort_charges` | `relevant` | C3 | Which charge states each survivor carries on to the distortions. `relevant` carries on its stable charge states, its other bound ones within `charge_margin` of its lowest, and a band state one charge beyond a stable one at a band edge if a single point shows its carrier shallow and on the defect ([details](#c3-the-filter)). `stable` carries on the stable charge states and every band state. `screened` carries on every charge state with a usable energy. The last two run no single points. |
| `charge_margin` | `0.5 eV` | C3 | With `relevant`, also carries on a bound charge state whose formation energy comes within this of the defect's lowest somewhere in the gap, because a distortion may lower it that much and make it stable. Set it from what the distortions gain (the gain column of C5's table); `0` carries on the stable charge states alone. |
| `carrier_reach` | `1.0 eV` | C2, C3 | With `relevant`, a band state carries on only if its carriers lie at most this far inside their band: above the CBM for electrons, below the VBM for holes. A carrier deeper than that is free, and no distortion of the defect is likely to bind it. `screen_levelless` uses the same distance. |
| `carrier_fraction` | `0.2` | C2, C3 | With `relevant`, a band state carries on only if its carriers are spread over at most this fraction of the cell's atoms, as measured by their participation number. With `local_rule : either` or `enhancement`, the local enhancement can pass them too. `screen_levelless` uses the participation number alone. It must be above 0 and at most 1. |
| `distortions` | ShakeNBreak's (−0.6 to 0.6 in steps of 0.1) (*list*); `-0.4 -0.2 0.2 0.4` with `mace : false` | C4, C5 | ShakeNBreak's bond distortions of the nearest neighbours of the point the defect is distorted around. `-0.4` brings them 40 % closer, and `0.4` moves them 40 % further away. With MACE, each factor costs one cheap MACE relaxation per point, charge state and survivor. Without MACE, each costs one CASTEP relaxation in C5. There, the default four found the lowest structure of every charge state of CaO:Sb that the full set found, and half the ±0.6 runs failed or didn't finish relaxing. |
| `distort_starts` | `2` | C4, C5 | How many of the lowest distinct minima of a defect's MACE relaxations, pooled over its charge states, C5 relaxes with CASTEP in every charge state, beside the start. Each costs one relaxation in the screening cell per charge state. At least 1. |
| `distort_around` | `auto` | C4 | The point the distortions are made around. `auto` uses a single defect's site, the centre of a complex whose components are nearest neighbours (within 1.25 host bond lengths of each other), or each component in turn for a more spread-out complex. `centre` uses the mean of the components' positions (or an atom within 0.5 Å of it), `each` uses every component in turn, `anchor` the first component's atom or vacant site, and `vacancy` the vacant site (or the first atom, for a defect without one). A single defect always uses its own site. |
| `%block oxidation_states` | guessed | C4 | One `El  value` per line, for ShakeNBreak's count of how many neighbours to distort. The count is the charge state minus the sum, over the defect's components, of the oxidation state put on each site minus that site's own. That many neighbours are moved, or 8 minus that number if it is above 4. Without the block, pymatgen guesses the host's oxidation states, and each dopant takes its common oxidation state closest to that of the element it replaces. |
| `rattle_stdev` | 10 % of the host bond | C4 | The standard deviation, in Å, of the random moves of the other atoms. |
| `rattle_dmin` | 80 % of the host bond | C4 | The shortest distance, in Å, between atoms that the random moves may produce. |
| `distortion_min_gain` | `0.05 eV` | C5, C6 | How much lower than the screened structure a new structure must be to count as found. C5 uses it for its verdict, and C6 then tries such a structure in the defect's other charge states. |
| `share_rounds` | `2` | C6 | How many rounds of trying winning structures in the defect's other charge states. |
| `keep_structures` | `1` | C6 | How many distinct structures of each defect and charge state, lowest first, go on to C9. C9 relaxes them all and takes the lowest as the ground state. |
| `electronic_cell` | from C7 | C7, C8 | Fixes the electronic cell yourself: a length (`20 ang`), n copies of `transform`, or `screening` for the screening cell. C7 then measures nothing. C8 warns if the cell doesn't fold every valley of the band edges onto Γ. |
| `band_spread_tol` | `0.05 eV` | C7, D2 | In C7, the most a defect level may spread across the 2×2×2 k-points, while staying on the defect at every one, for a size to be the electronic cell. In D2, the most each band of an excitation may spread across the production k-points for its ΔSCF to run there; otherwise it runs at Γ. |
| `excite` | `true` | C3, C9 | Runs C9. Only defects with an excitation that passes, and every native defect, go on to phase D, and native defects skip C3's property filters. With `false`, everything C6 kept goes on, and E4 has no excitations for phase F. |
| `excite_spin` | `2` | C9 | The ground-state spin that C9 excites, in unpaired electrons as CASTEP counts it (2 is a triplet), or `any`. |
| `spin_tol` | `0.3` | C9 | How far the final spin may be from `excite_spin`. |
| `local_fraction` | `0.2` | C7, C9, D2 | A band counts as localised on the defect when its participation number is at most this fraction of the cell's atoms. |
| `local_rule` | `participation` | C3, C7, C9, D2 | How a band counts as being on the defect. `participation` uses the participation number alone (`carrier_fraction` in C3, `local_fraction` elsewhere). `either` accepts that, or a local enhancement of at least `local_enhancement`. `enhancement` uses the local enhancement alone. C3's and C9's tables give the enhancement beside the participation number whatever the rule. It does not apply to C2's level-less check, or to the check that the promoted electron stays on the defect in C9 and D2. |
| `local_radius` | 1.5 host nearest-neighbour distances | C3, C7, C9, D2 | The radius, in Å, of the defect region for the local enhancement: the atoms within this distance of any of the defect's sites, a vacant site included. |
| `local_enhancement` | `3` | C3, C7, C9, D2 | With `local_rule : either` or `enhancement`, the local enhancement a band needs to count as being on the defect. The enhancement is the band's share of its weight in the defect region, divided by the region's share of the cell's atoms, so it is 1 for a band spread evenly. Its largest possible value is 1 over the region's share, which grows with the cell, so set the threshold for your cells from C3's and C9's tables. |
| `excite_reach` | `1.0 eV` | C7, C9, D2 | How far inside a band a localised level still counts as a defect level (a resonance). |
| `excite_min` | `0.4 eV` | C9, D2 | The smallest ZPL (or vertical energy, with `excite_relax : false`) that passes. |
| `excite_window` | none | C9, D2 | Two energies in eV, `lowest highest`, between which the ZPL must lie (or the vertical energy, with `excite_relax : false`). Without it, any converged excited state of at least `excite_min` passes. |
| `excite_min_dw` | none | C9, D2 | The smallest one-dimensional Debye–Waller estimate that passes, for example `0.05`. |
| `excite_relax` | `true` | C9, D2 | Relaxes the excited state, which gives the ZPL, ΔQ and the one-dimensional estimates. `false` gives only the vertical energy, for a CASTEP build whose ΔSCF has no excited-state forces; F1 then has no excited structure to draw a path to. |
| `%block excite_overrides` | none | C9, D2, F1 | Any other `.param` keywords for the ΔSCF runs and their ground states. They are applied after `screen_overrides` (in C9) or `production_overrides` (in D2 and F1), and after `metals_method : dm`. For example, `deltascf_smearing : 0.01` for degenerate levels, or more `nextra_bands`. |
| `validate` | `false` | C10 | Runs C10, the finite-size test of the screening cell. Nothing later uses its results. |
| `validate_defects` | every defect C6 kept | C10 | The defects to test, by B1's ids (such as `d001 d002`). Two or three are enough, because each needs relaxations in some of the ladder's largest cells. |
| `validate_sizes` | `3` | C10 | How many sizes of the ladder above the screening cell to run. The reference line goes through them. |
| `validate_tol` | `0.05 eV` | C10 | An estimate passes for a defect when its error is within this in every charge state, and in every transition level between them. |
| `validate_gamma` | `true` | C10 | Also runs a Γ-only single point, at the production cut-off, of every structure C10 relaxed, to compare with its k-point energy. |
| `%block elastic_constants` | none | C10 | The host's elastic constants, in GPa, in the Cartesian axes of `host_cell`: one line `C11 C12 C44` for a cubic host, or six lines of six numbers (the Voigt stiffness matrix). C10's stress estimate needs it. Your functional's own values are best. |

### D: production

Details: [Phase D](#phase-d-the-production-runs).

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `%block production_overrides` | none | C10, D1, D2, F1, F2 | `.param` keywords for the production runs (relaxations, single points and ΔSCF runs), such as `geom_energy_tol`, `geom_force_tol`, `geom_max_iter` and `elec_energy_tol`. A relaxation that reaches `geom_max_iter` is flagged and left out of phase E, so raise it here if needed. States with spin 0 run without spin polarisation, unless this block sets `spin_polarized`. |
| `freeze_radius` | `0` (off) | D1 | An untested idea: holds fixed every atom further than this (in Å) from all of the defect's components, with `%block ionic_constraints`. Compare it with a full relaxation before relying on it. |

### E: thermodynamics

Details: [Phase E](#phase-e-thermodynamics).

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `charge_correction` | `lz` | C3, C10, E2 | The image-charge correction for charged defects, with ε₀ from A2.3: `lz` (Lany–Zunger), `mp` (first-order Makov–Payne) or `none`. It is used for the screening hull, C10's sizes and the final formation energies. |
| `gap` | from A2.2 (in C3, the screening cell's) | C3, E3, E4 | The band gap to use. In C3 it sets the range of Fermi levels over which the hull and the stable charge states are judged, and so which charge states carry on. In E3 and E4 it sets the range of Fermi levels, the window in which transition levels are found, the formation energies at the CBM, and the free carriers (the conduction bands are shifted by the difference). Put an experimental or hybrid-functional value here. The defect energies themselves are not corrected. |
| `fermi_temperature` | none | E3 | Finds the self-consistent Fermi level, and the defect and carrier concentrations, at this temperature (in K), at each chemical-potential limit. It does this for each set of dopants on its own: the native defects alone, each dopant with them, and each mixture of dopants that one defect brings in. Only the defects that reached phase D are included. |
| `quench_temperature` | none | E3 | With `fermi_temperature`, freezes each defect's total concentration at `fermi_temperature`, then shares it out between its charge states at this temperature (in K). |
| `deep_level_margin` | `0.5 eV` | E4 | A transition level at least this far from both band edges counts as deep, and E4 lists it. |

### F: lineshapes

Details: [Phase F](#phase-f-the-luminescence-lineshapes). F2's model of each defect is trained with the
`model_*` settings. How its trainings and phonon calculations run (`model_jobscript`,
`model_command` and `model_device`) goes in `NAME.run`.

| Keyword | Default | Steps | What it does |
|---|---|---|---|
| `ccd_points` | `-0.4 -0.2 ... 1.4` (*list*) | F1 | Where F1's single points go along the line from the relaxed ground state (0) to the relaxed excited state (1). At least three. |
| `lineshape_temperature` | `10 K` | F1, F2 | The temperature of the lineshapes, which sets the phonons' Bose occupation (0 for none). |
| `lineshape_sigma` | `0.006 eV` | F1, F2 | The Gaussian width of each phonon line, which broadens the spectral function. |
| `lineshape_gamma` | `0.002 eV` | F1, F2 | The Lorentzian half-width of the ZPL. |
| `lineshape` | `false` | F2 | Runs F2, the lineshape from all the phonons. |
| `lineshape_displacements` | `30` | F2 | How many randomly displaced copies of each charge state's ground state go into the model's training data, as single points. |
| `lineshape_amplitude` | `0.02 ang` | F2 | The standard deviation of those random displacements, for each Cartesian component. |
| `lineshape_host` | `5` | F2 | How many randomly displaced copies of the pristine electronic cell go into the training data. |
| `lineshape_length` | `30 ang` | F2 | The image distance of the big cell for the phonons. If the electronic cell is bigger, it is used instead. |
| `lineshape_method` | `forces` | F2 | `forces` projects the phonons onto the excited state's forces at the ground state's structure. `displacements` projects them onto the displacement between the two relaxed states. |
| `lineshape_delta` | `0.01 ang` | F2 | The finite-difference step for the force constants. |
| `model_command` | `mace_run_train` | F2 | In `NAME.run`. The training command. The workflow adds the heads, the charge embedding and the settings below. |
| `model_jobscript` | none | F2 | In `NAME.run`. A Slurm template, as a file or as `%block model_jobscript`, for running each training and each phonon calculation as a job, best on a GPU ([details](#the-model-job-template)). Without it, they run on the machine where `dwf.py` runs. |
| `model_device` | `mace_device` | F2 | In `NAME.run`. Where the trainings and phonon calculations run: `cpu` or `cuda`. |
| `model_epochs` | `300` | F2 | The number of training epochs (`mace_run_train`'s `--max_num_epochs`). |
| `model_r_max`, `model_channels`, `model_max_L`, `model_batch` | `5 ang`, `64`, `1`, `4` | F2 | The model's cut-off radius, number of channels, symmetry order and batch size. |
| `model_train_args` | none | F2 | Anything else to pass to `mace_run_train`, for example `--swa`. |

### Runner settings

These keywords control how the CASTEP jobs run, and go in `NAME.run`. They apply to every CASTEP
step, and a runner block can change them for some steps ([details](#cores-nodes-and-walltimes-for-each-step)).
A runner block holds only runner keywords, and may hold its own `%block partitions`. The MACE and
model jobs use only `submit_cmd`, `status_cmd` and `poll` from here, and `cores_per_node` for the
default `mace_pack`. `README_runner.md` explains these settings in more detail.

| Keyword | Default | What it does |
|---|---|---|
| `jobscript` | required | Your CASTEP job template, as a file or as `%block jobscript` ([details](#the-castep-job-template)). It needs `{SEED}` where the seedname goes, and either `{NCORES}`, or, with `cores_per_node`, `{NODES}`, `{TASKS_PER_NODE}` and `{CPUS_PER_TASK}`. With `charging : core`, `{CPUS_PER_TASK}` is required. The template's `--time` is the longest any job may run, unless `max_walltime` is set. |
| `cores_per_node` | none | The number of cores per node (288 on Cirrus, 128 on ARCHER2, 40 on young-ng). Jobs are then laid out as nodes times processes per node, chosen for k-point parallelisation. |
| `charging` | `node` | How the machine charges, with `cores_per_node`. `node`: whole nodes, never shared (ARCHER2, young-ng), so every job fills its nodes, up to `max_nodes`. `core`: shared nodes, charged by the core (Cirrus), so a job gets up to `max_cores` processes and asks for just the cores it needs on one node, or for whole nodes with `--exclusive` once it needs more than one node. |
| `max_nodes` | `1` | The most nodes a job may use (with `cores_per_node`). With `charging : core`, by default as many as `max_cores` needs. |
| `max_cores` | `32` | The most MPI processes a job may use, without `cores_per_node` or with `charging : core`. |
| `cores` | none | An exact core count for every job. |
| `%block partitions` | none | One partition per line: `name  GB_per_core  [max_cores]  [#SBATCH options]`, for example `highmem  5.33` on Cirrus or `highmem  4  --qos=highmem` on ARCHER2. A job goes on the first partition where it fits in memory with full nodes (with `charging : core`, with one core per process). If none fits, it goes where a layout with fewer processes per node works best (with `charging : core`, where more cores per process take the fewest cores in total). A block inside a runner block replaces the whole list for those steps. |
| `mem_per_core` | none | Without `%block partitions`, the memory per core (in GB) that jobs must fit in. A job that can't fit is warned about; with `charging : core` it gets more cores per process. |
| `mem_safety` | `1.05` | A safety factor on the memory estimated from the dry run. |
| `mem_replicated` | `auto` | The fraction of the dry run's memory that every process keeps its own copy of. `auto` starts at 0.25 and is then measured from each finished job. |
| `baseline_mb` | none | Replaces CASTEP's baseline memory estimate, in MB. |
| `omp_threads` | `1` | `auto` or a number: OpenMP threads per process, on cores left idle when nodes are under-filled to fit the memory (with `charging : core`, on the extra cores a process gets for its memory). |
| `max_walltime` | the template's `--time` | The longest a job may run (`H:MM:SS` or `D-HH:MM:SS`), instead of the template's `--time` or a partition line's. A step's first jobs ask for this. With `walltime : auto`, later jobs ask for less once finished jobs show what they need. A relaxation stops shortly before this time and carries on in a new job; a single point cannot, so give single points enough time. |
| `walltime` | `auto` | `auto`: once some jobs have finished, later ones ask for the time they need, estimated from the measured time per SCF cycle, instead of the longest. `fixed`: always ask for the longest. |
| `walltime_safety` | `1.5` | A safety factor on the walltime estimate. |
| `sp_walltime` | none | The walltime (`H:MM:SS`) of the first single points, before there is anything to estimate from, if it is shorter than the longest. One that runs out of time is resubmitted with the longest. |
| `max_restarts` | `10` (`0` for the screening steps) | How many times a job that runs out of time, or stops in a way the runner can recover from, is resubmitted. A relaxation carries on from its `.check` file. |
| `delete_check` | `false` | Deletes each calculation's `.check` file once it has finished, because these files can be large. |
| `dryrun_on` | `compute` | Where the dry runs go. `compute`: as small batch jobs made from your template. `login`: on the machine where `dwf.py` runs, with `dryrun_cmd`. On ARCHER2, don't send dry runs to the shared `serial` partition with a whole-node template, which it rejects; use `login`, or `dryrun_partition : standard`. |
| `dryrun_cmd` | `castep.mpi --dryrun {seed}` | The command for `dryrun_on : login`, for example `castep.serial --dryrun {seed}`. |
| `dryrun_timeout` | `900 s` | How long a dry run on the login node may take. |
| `dryrun_jobscript` | the job template | A separate template for the dry-run jobs. |
| `dryrun_partition`, `dryrun_time`, `dryrun_options` | none | The partition, time and other `#SBATCH` options of the dry-run jobs. |
| `dryrun_cores`, `dryrun_mem_gb` | `1`, `4` | The processes and memory (in GB) of a dry-run job. With `charging : core`, it asks for the cores that hold that memory. |
| `dryrun_pack` | `1` | With `dryrun_on : compute`, runs up to this many of a step's dry runs in one job, one process each ([details](#dry-runs)). It needs a template whose CASTEP line uses `srun`. |
| `submit_cmd` | `sbatch` | The command that submits a job. |
| `status_cmd` | `squeue` or `qstat` | The command that lists queued and running jobs. |
| `poll` | `120 s` | How often, in seconds, the queue is checked. |
| `max_jobs` | no limit | The most jobs, and dry runs, of one step in the queue at once. With `array`, each task of an array counts, and with `pack` as well, each task is a node of several jobs. It is taken up while `dwf.py` runs: lowering it cancels the newest jobs that haven't started, which go back into the workflow's queue. |
| `tolerate_failures` | `false` (`true` for the screening and production steps) | When a job fails, it is marked as failed and the others carry on, instead of the run stopping. `--resubmit-failed` starts failed jobs again. |
| `pack` | `1` | Runs up to this many of a step's jobs side by side on one node, in one Slurm job ([details](#several-jobs-in-one-slurm-job-pack)). With `array`, the packs go as job arrays, one pack per task. It needs `cores_per_node`, and a template whose CASTEP line uses `srun`. |
| `array` | `1` | With Slurm, sends a step's jobs as job arrays of up to this many tasks, instead of one `sbatch` each ([details](#job-arrays-array)). Jobs planned alike go in one array. `max_jobs` still counts every task, and the queue is topped up with a new array once `array_min` places are free. Keep it within the site's array limit. |
| `array_min` | a quarter of `array` (or of `max_jobs`, if smaller) | With `array`, how many places in the queue must be free before another array is sent, which is the fewest tasks such an array has (unless fewer jobs are left). A bigger value sends fewer, bigger arrays, but the queue runs lower while the workflow waits. It is capped at `array` and `max_jobs`. |

`--prepare-only`, `--no-wait`, `--resubmit-failed` and `--force` are options on the command line,
not keywords in the project's files.

### Retired keywords

A project file that still uses a retired keyword stops with a message saying what to do instead.
These keywords have been retired:

- `model`, `model_hybrid`, `model_hybrid_points`, `model_hybrid_fraction`, `hybrid_param`,
  `hybrid_cell`, `model_rattles`, `model_rattle_stdev`, `model_force_tol`, `model_rounds`,
  `search_distortions`, `search_rattles`, `search_fmax`, `search_steps`, `search_keep`, and
  `%block runner_hybrid`, `runner_dataset` and `runner_check` went with the old D1 to D5, which
  trained a ground-state model of each defect. C6 now ranks C5's relaxations instead, sharing
  structures between charge states. (`--split` leaves these settings out.)
- `series_defect`, `series_charge`, `series_sizes`, `series_choice` and `%block runner_series` went
  with the CASTEP size series of one defect. B2 now scans every candidate with MACE.
- `series_tol` and `%block runner_cells` went with the old E0's size series of each defect. Every
  defect now runs in the electronic cell, and C10 tests the finite-size error on a few.
- `finetune`, `finetune_args` and `%block runner_finetune` went with the old D2. F2 trains its own
  model on the production runs.
- `scan_sizes` is now `scan_lengths`, in Å.
- `finetuned_model` went; B2 and C1 use `mace_model`.
- `dispersion_check`, `dispersion_tol`, `dispersion_defect` and `%block runner_dispersion` went with
  the old C2b, and `size_check`, `size_check_window`, `size_check_max`, `size_check_defects`,
  `size_check_cell` and `%block runner_sizecheck` with the old C2c.
- `triage` and `triage_window` became `configuration_margin`. `zpl_window` went, because C9 filters
  on the ΔSCF ZPL.
- `decay_length_multiple` and `electronic_depth` went with the estimate of the Γ-only floor from the
  band masses. B3 now requires every band-edge valley to fold onto Γ, and C7 measures how far the
  survivors' levels spread, which sets the electronic cell.
- `distort_cell` went when C4 to C6 moved to the screening cell for good, and `band_state_cell`
  before it.

---

## The other input files

The project's two files name the other input files. This section describes each one, and what the
workflow does with it. For the CASTEP files, the tables list only the keywords the workflow sets,
changes or removes. Every other keyword is passed on to the jobs exactly as you wrote it.

### The production `.param`

This is your own CASTEP `.param` file, named by `param`. A1 copies it into
`A_host/production.param`, and every later job starts from that copy. Any keyword not in this table
is passed on to every job unchanged, for example `xc_functional`, `elec_energy_tol`,
`smearing_width`, the mixing settings and the geometry tolerances.

| Keyword | What the workflow does with it |
|---|---|
| `task` | Set for every job: `geometryoptimization` for relaxations, `singlepoint` for single points, and `dielectric_task` for A2.3. Yours is ignored. |
| `cut_off_energy` | A1 sets it on each convergence run, and writes the converged value into `production.param` in place of yours. With `converge : false`, yours is kept. The screening runs (C2, C3, C5, C6, C7 and C9) and A3.1's phases use `screen_cutoff` instead, if it is set. |
| `basis_precision` | Removed by A1 when it sets `cut_off_energy`. |
| `charge` | Set for each job to its charge state. It is removed from `production.param`, and from the host, competing-phase and pristine-supercell jobs. Leave it out of your file. |
| `spin` | The starting total spin, in unpaired electrons, set for each defect job. C2 takes it from `screen_spins`. C5, C6, C9 and C10 take the final spin of the screening run. D1 takes the final spin of C9's relaxed ground state, and D2, F1 and F2 take D1's (a ΔSCF run takes its ground state's). It is removed from `production.param` and from the host and phase jobs, unless a phase's line sets it. It is only a starting value: with `fix_occupancy : false`, CASTEP holds it for `spin_fix` SCF cycles and then lets it relax. |
| `spin_polarized` (or `spin_polarised`) | Either spelling works, and a job that sets it replaces yours, whichever spelling you used. It is `true` on every screening run, and on C10, D1, D2, F1 and F2 runs with a non-zero spin. It is `false` for their spin-0 states, unless `%block production_overrides` sets it, and for A2.3 without `dielectric_param`. The host and phase jobs use yours. |
| `fix_occupancy` | `true` for A2.3 without `dielectric_param`, and `false` for phases marked `metal`. Otherwise yours is used. |
| `geom_max_iter` | `screen_max_steps` on the screening relaxations. Elsewhere, yours or `%block production_overrides`. A production relaxation that reaches it is flagged and left out of phase E. |
| `write_cell_structure` | Set to `true` on relaxations, because the workflow reads their final structure from `<seed>-out.cell`. |
| `run_time` | Set on relaxations to a little less than the job's walltime, so that CASTEP stops cleanly and writes its `.check` file before the time limit. It is not set on the screening runs, which are not restarted. |
| `calculate_stress` | `true` on C10's runs, which need the stress tensor. Otherwise yours is used. |
| `continuation` | Yours is removed. It is set to `default` when a relaxation is resubmitted to carry on from its `.check` file; this removes any `reuse`, because CASTEP takes one or the other. |
| `reuse` | Yours is removed. The ΔSCF runs (C9, D2 and F1) set it to their ground state's `.check` file. |
| `metals_method` | `dm` on the ΔSCF runs and their ground states (C9, D2 and F1), because CASTEP's ΔSCF constraints need density mixing, unless `%block excite_overrides` sets it. Elsewhere, yours is used. |
| `calculate_deltascf`, `deltascf_method`, `deltascf_checkpoint`, `%block deltascf_constraints` | Set on the excited-state runs only (C9, D2 and F1): `true`, `simple`, the ground state's `.check` file, and the occupations of the two bands. The constraints empty the occupied band and fill the empty one, in one spin channel. The band numbers, as CASTEP counts them in that channel, are the same at every k-point. |
| `pdos_calculate_weights` | Set to `true` on every run whose band weights the workflow reads. These runs write a `.pdos_weights` file, which holds the weight of each band on every atomic orbital, and the participation numbers and local enhancements are worked out from it. The runs are C2's single points for `screen_levelless`, C3's band-state single points, C7's k-point single points, the ground-state single points of C9 and D2, and the ΔSCF runs of C9 and D2. In the ΔSCF runs, the weights show whether the promoted electron is still on the defect. |

`%block screen_overrides` and `%block production_overrides`, in `NAME.parameters`, set further
keywords for the screening and production runs. The options on a `%block phases` line set keywords
for that phase alone.

### The host `.cell`

The host `.cell` file is named by `host_cell`. The workflow reads its structure once, and A2.1
relaxes it. Every job gets its own structure and k-points, and everything else in the file is copied
into every job's `.cell`.

| Keyword | What the workflow does with it |
|---|---|
| `%block lattice_cart`, `lattice_abc` | The host lattice. It is read once, and replaced in every job. |
| `%block positions_frac`, `positions_abs` | The host atoms. They are read once, and replaced in every job. |
| `kpoints_mp_grid`, `kpoints_mp_spacing` (or the `kpoint_` spellings) | Used only as a fallback: with `converge : false` and no `kspacing`, the production spacing is taken from them. Every job gets its own `kpoint_mp_grid`, and A2.2 also gets a `kpoint_mp_offset` that centres its grid on Γ. |
| `%block species_pot` | Copied into every job, so list the dopants too. Without it, CASTEP generates its default on-the-fly potentials for every element. `dielectric_cell`'s block replaces it for A2.3. |
| `symmetry_generate`, `symmetry_tol`, `snap_to_symmetry` | Kept for the host, the competing-phase solids and the pristine supercells. Removed for defect cells and molecules, which run without symmetry. |
| `fix_all_cell` | Set for every job: `true`, except in the variable-cell relaxations (A2.1 and the competing-phase solids). |
| `%block kpoints_list`, `symmetry_ops`, `ionic_constraints`, `ionic_velocities`, `cell_constraints` | Dropped, because they refer to the primitive cell's k-points or atoms. (`freeze_radius` writes its own `ionic_constraints`.) |
| `SPIN=` on an atom | Written for each job on the atom that carries the starting spin, which is the defect's first component. |
| any other keyword or block | Copied unchanged into every job, for example `species_mass`, `hubbard_u` or `external_pressure`. |

### The dielectric `.param` and `.cell`

These two files, named by `dielectric_param` and `dielectric_cell`, are used only for A2.3's DFPT
calculation. CASTEP's DFPT needs norm-conserving pseudopotentials, fixed occupancies and no spin
polarisation.

| File | What it must hold | What the workflow does with it |
|---|---|---|
| `dielectric_param` | `fix_occupancy : true`; no `spin_polarized : true`; a `cut_off_energy` suited to norm-conserving potentials (check that ε has converged with it); no `charge` or `spin`. | It is used in full as the calculation's `.param`, with `task` set to `dielectric_task`. Nothing else is added or removed. |
| `dielectric_cell` | A `%block species_pot` with norm-conserving potentials, for example the single line `NCP`, which selects CASTEP's on-the-fly norm-conserving library. | It is read like `host_cell`: its structure and k-points are ignored (the calculation uses the relaxed host and the production spacing), and the rest is copied into the calculation's `.cell`. For phonon tasks, A2.3 adds `%block phonon_kpoint_list` with q = Γ. |

### Competing-phase structure files

Each line of `%block phases` is `name  structure-file  [options]`. The file can be a `.cell`, from
which the lattice and positions are read, or any format ASE can read, such as `.cif` or `POSCAR`.
Only the structure is used. The settings come from `production.param` (with `screen_cutoff` and
`%block screen_overrides` in A3.1), from the host `.cell`'s `species_pot` and other keywords, and from
the line's options:

| Option | What it does |
|---|---|
| `molecule` | Relaxes the atoms only, in the file's own box, at the Γ point, without symmetry. Make the box big enough, and slightly uneven. |
| `metal` | Sets `fix_occupancy : false`, unless the line sets it. Also give a smearing width (`smearing_width=...`), and usually a finer `kspacing=`. |
| `kspacing=0.03` | This phase's own k-point spacing, in 1/Å, instead of the production spacing. |
| `keyword=value` | Any other `.param` keyword, for this phase only, for example `spin=2 spin_polarized=true` for O₂. |

Solids relax their lattice and atoms, with symmetry.

### The CASTEP job template

The CASTEP job template, named by `jobscript`, is your usual CASTEP job script with placeholders in
it. The runner fills them in for each job:

| Placeholder | Replaced by |
|---|---|
| `{SEED}` | the job's seedname (required) |
| `{NCORES}` | the number of MPI processes (on machines without `cores_per_node`) |
| `{NODES}`, `{TASKS_PER_NODE}`, `{CPUS_PER_TASK}` | the layout, with `cores_per_node`: nodes, processes per node, and cores per process |
| `{JOBNAME}` | the job's name |
| `{NKPTS}` | the number of k-points |
| `{PARTITION}` | the partition chosen |
| `{MEM_GB}`, `{MEM_MB}` | the estimated total memory |
| `{MEM_PER_NODE_GB}` | the estimated memory per node |
| `{MEM_PER_CORE_GB}`, `{MEM_PER_CORE_MB}` | the estimated memory per process |

The runner also sets `#SBATCH --partition` (with the partition line's extra options) and `--time`
itself, replacing the template's lines in either spelling. The template's `--time` is the longest
any job may run, unless `max_walltime` is set. The runner sets `OMP_NUM_THREADS`, and when a job uses
threads, adds `OMP_PLACES`, `SRUN_CPUS_PER_TASK` and `--cpus-per-task` if they are missing. With
`charging : core`, it adds `#SBATCH --exclusive` to a job on whole nodes, and removes the template's
`--exclusive` from a job on part of a node. A dry-run job (with `dryrun_on : compute`) is made from
the same template, or from `dryrun_jobscript`, with the CASTEP line run as one process with
`--dryrun`.

The example's template for Cirrus, `cirrus.sh`, is written for `charging : core`. Cirrus takes no
`--mem` request, because a job's memory comes with its cores.

```bash
#!/bin/bash
#SBATCH --job-name={JOBNAME}
#SBATCH --time=24:00:00
#SBATCH --nodes={NODES}
#SBATCH --ntasks-per-node={TASKS_PER_NODE}
#SBATCH --cpus-per-task={CPUS_PER_TASK}
#SBATCH --account=<budget>
#SBATCH --partition=standard
#SBATCH --qos=standard

module load castep

export OMP_NUM_THREADS=1
export OMP_PLACES=cores
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

srun --distribution=block:block --hint=nomultithread castep.mpi {SEED}
```

`archer2.sh` is the same for ARCHER2 (`charging : node`), with whole nodes, and `young_ng.sh` is the
template for young-ng.

### The MACE job template

The MACE job template, named by `mace_jobscript`, is a Slurm script for one MACE job. It has your
usual header (account, partition, QoS, one node, and a `--time` long enough for the job's share of
the relaxations), the modules and environment that mace-torch needs, and one line with `{COMMAND}`.
On Cirrus (`cirrus_mace.sh`), the job asks for just the cores its workers use:

```bash
#!/bin/bash
#SBATCH --job-name={JOBNAME}
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={NCORES}
#SBATCH --account=<budget>
#SBATCH --partition=standard
#SBATCH --qos=standard
module load cray-python
{COMMAND}
```

On ARCHER2 (`archer2_mace.sh`), which hands out whole nodes, the template asks for `--nodes=1` and
`--exclusive` instead.

| Placeholder | Replaced by |
|---|---|
| `{COMMAND}` | One line per worker, `mace_pack` of them, each running in the background, followed by `wait`. Each line runs `env OMP_NUM_THREADS=<mace_threads> <mace_python> <dwf.py> --mace-worker tasks.json`, with its output in `worker_NN.log`, and every worker reads the same list, `tasks.json`. Anything in front of `{COMMAND}` on its line goes in front of each worker. For example, `srun --exact --ntasks=1 --cpus-per-task=8 {COMMAND}` starts each worker with its own `srun`. Without it, the workers run directly on the job's node, which is enough for one node. |
| `{JOBNAME}` | `dwf_mace_<step>_job_NNN` |
| `{NCORES}` | the cores the job's workers use: the number of workers times `mace_threads` |

**On GPUs**, where there are any, MACE relaxations run far faster than on CPU cores. Give the step's
block `mace_device : cuda` and a GPU template, with a small `mace_pack` (about 4, since each worker
holds its own cell on the GPU) and a small `mace_threads` (2). The workers share the job's one GPU, so
ask for one GPU per job. The example's template for young-ng's A100s, `young_ng_gpu.sh`, is also used
for F2's model jobs. Its header asks for `--cpus-per-task={NCORES}` and `--gres=gpu:1`, and
`CaO_screen.run` has a GPU block for B2, commented out, beside its CPU block.

Each MACE job's folder (`<phase>/jobs/mace_<step>/job_NNN/`) holds:

- `job.sh`, the job script;
- `tasks.json`, the job's list of relaxations, biggest first, with their structures and settings;
- `claims/`, with one file for each relaxation a worker has taken, saying which node, which process
  and when;
- each worker's log, with a line for each relaxation it finished, and a last line saying how many it
  did and how long it worked once nothing was left;
- `progress.txt`, with every worker's finished relaxations in one list, in the order they finished,
  under a count such as `200/398 relaxations done (1 failed), the last at 14:02:11` (to see every
  job's count at once, run `grep -m1 done job_*/progress.txt`);
- `slurm-<id>.out`, and, once every worker has finished, a file called `finished`.

Each worker writes every relaxation's result to its own file in `B_candidates/mace/` (or, for C4,
`C_screen/mace/`) as soon as it has it. A step's own block in `NAME.run` (`%block runner_scan` for
B2, `runner_prerelax` for C1 and `runner_distort` for C4) can give its jobs their own template and a
`max_walltime`, which then becomes their `--time`.

### The model job template

The model job template, named by `model_jobscript`, is a Slurm script for one model job: one of F2's
trainings or phonon calculations. These run best on one GPU (`model_device : cuda`). The template
has your usual header, the environment that mace-torch needs (with CUDA on a GPU), and one line with
`{COMMAND}`. The example's template for young-ng's A100 GPUs, `young_ng_gpu.sh`, is also the one its
GPU MACE jobs use:

```bash
#!/bin/bash -l
#SBATCH --job-name={JOBNAME}
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={NCORES}
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

module purge
module load ucl-stack/2025-12
module load python                           # the Python your environment was built on
source $HOME/Scratch/dwf_venv/bin/activate   # your environment with mace-torch

{COMMAND}
```

Cirrus has no GPU nodes, so the example's Cirrus template, `cirrus_model.sh`, runs each model job on
72 CPU cores of a standard node instead (`model_device : cpu`).

| Placeholder | Replaced by |
|---|---|
| `{COMMAND}` | `bash -c 'cd <folder> && <command> > <log> 2>&1'`, with anything in front of `{COMMAND}` on its line put in front of it. The command is either the training (the command in the folder's `train.sh`, logged to `train.log`) or a phonon calculation, `env OMP_NUM_THREADS=<mace_threads> <mace_python> <dwf.py> --phonon-worker spec.json` (logged to `phonons.log`). |
| `{JOBNAME}` | `dwf_model_<defect>` or `dwf_phonons_<excitation>` |
| `{NCORES}` | `mace_threads` |

Each job's folder holds `job.sh`, `job.json` (with its Slurm job id) and its log.

### The job runner's own input files

The job runner can also run without the workflow, from its own input files: a size-series file
(`python3 dwf.py --conv NAME`, which reads `NAME.conv`) or a batch file
(`python3 dwf.py --batch FILE`). `python3 dwf.py --conv-example` prints an annotated `.conv` file.
`README_runner.md` describes both files and every keyword they take.

---

## Testing so far, and what to check on a first run

### How the workflow has been tested

Most of the testing used a mock CASTEP and a mock Slurm, together with the real MACE (the
`medium-mpa-0` model), ShakeNBreak 3.4.4, pymatgen and spglib, on CaO doped with Sb. The mock CASTEP
gives made-up energies, spins and band structures. So these runs check the workflow's logic, not its
physics.

`dwf.py` replaced five earlier scripts, one per phase. Three test projects were run from scratch with
both, and gave the same results at every step: the energies, spins and gap levels of every run, the
survivors, distortions and rankings, the production energies, and the formation energies, transition
levels and Fermi levels. Carrying on after a run was killed part-way through a step, changing a
setting (which re-ran the affected steps and reused the finished jobs), `--redo`, running single
steps and phases, `--until` and `--status` were all tested as well.

Most features added since then were tested on made-up CASTEP output, written in CASTEP's own formats:
`.castep` files with geometry steps and forces, `.bands` files, and `.pdos_weights` files in either
byte order. Where MACE or a model trainer was needed, simple stand-ins took their place, such as a
model that pulls every atom back to its rock-salt site, which is exactly harmonic. Each test checked
the feature against a result known in advance. For example, F1's parabola fits recovered the phonon
energies and Huang–Rhys factors of known curves, and F2's Huang–Rhys factor matched a hand
calculation for the stand-in model to 0.1 %.

The whole workflow has not been run against the mock CASTEP since phase D was split out of phase C.
The later reorganisations, including the move of the electronic cell to C7 and C8 and the local
enhancement, were tested step by step, not end to end.

### What the real runs have shown

The first real run (CaO:Sb on ARCHER2) stopped after A2.1. CASTEP lists the atoms in its output
grouped by species, in order of atomic number, and keeps the order of the `.cell` file only within
each species. The scripts had expected the `.cell` file's order. They now match CASTEP's atoms to
their own by element, whatever order CASTEP uses.

The CaO screen in the example folder has since run phases A and B on young-ng with the real CASTEP
and MACE, and its C2 screening was under way in December 2026. Several lessons came from it and from
users' runs:

- **MACE and vacancies.** A foundation model has no electrons to keep in a vacancy, so it relaxes
  the ions around a neutral vacancy as if the vacancy were charged, and that relaxation reaches far.
  On a mock CaO, MACE's relaxation energy of the neutral O vacancy grew from 0.48 to 0.92 eV between
  54- and 144-atom cells. Look at B2's table before phase C. If vacancies never converge for this
  reason, a larger `scan_tol` is reasonable, because the production runs are in the electronic cell
  anyway.
- **doped and the Materials Project.** Older versions of doped and pymatgen could not read the
  Materials Project's current replies, which is why the requirements are strict. Asking doped for all
  33 dopants at once never finished, which is why each dopant is now given on its own.
- **Cell relaxations at a low cut-off.** Na's cell relaxation at `screen_cutoff : 500 eV` grew the
  cell by two thirds, and Be's and CaO₂'s never converged. This is why A3.1 runs single points by
  default.
- **Memory of a finer density grid.** With CASTEP 25.12, `fine_gmax : 35 1/ang` raised the dry run's
  estimate for a 320-atom CaO cell from 21.3 GB to 36.1 GB. This is why the examples leave it out.
- **Lighter screening files.** With CASTEP 25.12, `write_checkpoint : none` and
  `write_cst_esp : false` left a relaxation with only its `.bands`, `.geom`, `.castep` and `.bib`
  files. The finite basis set correction ran extra SCF cycles for the same final energy, which is why
  the screening runs turn it off.

### What has not been tested

These parts have not yet been tested with real programs:

- real CASTEP `.pdos_weights` files, for the local enhancement, C2's level-less check, C3's
  band-state test and C9 (their layout was taken from CASTEP's source);
- real CASTEP output for C7's k-point single points;
- real CASTEP ΔSCF runs (C9, D2 and F1);
- real CASTEP stress tensors (C10);
- real CASTEP output for the DFPT permittivity, and for the `.bands` files of spin-polarised runs;
- C3's cut across a dopant's sites on real energies;
- C4's search with the real MACE;
- real `mace_run_train` trainings with the charge embedding (F2; the command was checked, not run),
  and a phonon job on a real GPU;
- real Slurm for the MACE and model jobs, and for job arrays (with and without `pack`);
- real Cirrus jobs;
- `phases_from : doped` in the test environment, which had no Materials Project access.

### What to check on a first run

The checks below follow the order of a run. Each says what to look at and what would be wrong.

**Before phase A**

1. **The MACE jobs.** Before the first run, `python3 dwf.py NAME B2 --prepare-only` writes the MACE
   jobs' scripts to `B_candidates/jobs/mace_scan/prepared/`. Check that `job.sh` loads what mace-torch
   needs, and that `mace_python` and `dwf.py` are on a file system the compute nodes can see. For a big
   screen, give B2's jobs their own settings in `%block runner_scan`: more jobs (`mace_max_jobs`) and
   the time they need (`max_walltime`).

2. **The job plans on Cirrus** (`charging : core`). Look at the first `dryrun.sh` and `job.sh` of a
   step. `--nodes`, `--ntasks-per-node` and `--cpus-per-task` should match the plan in the log, with
   `--exclusive` only on jobs bigger than a node. Then check with
   `sacct -j <job id> --format=JobID,Partition,AllocCPUS,ReqMem,MaxRSS,Elapsed` that each job got the
   cores, and so the memory, it asked for, and how much memory it used. `mem_replicated : auto`
   measures memory from CASTEP's peak, so the plans tighten as jobs finish.

**Phase A**

3. **The dielectric constant (A2.3).** Give `dielectric_cell` (with norm-conserving potentials) and
   `dielectric_param`, or set `dielectric` yourself. Check that the `.castep` file has both
   "Optical Permittivity (f->infinity)" and "DC Permittivity (f=0)", and that `A_host/summary.txt`
   shows the values printed there.

4. **The band edges (A2.2).** They come from a uniform Γ-centred grid, not a band-structure path.
   Lower `bands_kspacing` if the edges may lie between grid points, or give `gap`.

5. **A3.1's calculations at a low `screen_cutoff`.** List the ones that failed, and how often each
   reverted, from `A_host/jobs/ref_phases`, with `grep -l "failed to converge" */*.castep` and
   `grep -c "reverting to earlier" */*.castep`. Many reverts mean an energy that jumps as the density
   grid changes: add `fine_gmax` to `%block screen_overrides` and run `--redo ref_phases`. A failure
   without reverts usually just needs more `phases_max_steps`. Each cell relaxation's `.castep` also
   gives `dEtot/dlog(Ecut)` near the top: the larger it is per atom, the further that element is from
   converged at `screen_cutoff`.

6. **doped's molecules** (`phases_from : doped`). A3.1's log names them and their boxes. A 15 Å box
   leaves at least 13 Å of vacuum around a small molecule, which is plenty at the Γ point. To check,
   relax one by hand in a 20 Å box with the same settings (its folder in `A_host/jobs/ref_phases/`
   has them). Its energy should change by no more than a few meV.

**Phase B**

7. **B2's table.** Read B2's table in `B_candidates/summary.txt` before phase C, with the MACE
   vacancy problem above in mind.

8. **Re-seeding and dropped candidates.** B2's log says how many candidates were re-seeded and how
   many of them then converged, and names those whose relaxation energy fell with size. In B2's table,
   `^` marks a size whose relaxation from the deepest minimum went deeper, and the last column gives
   the size that minimum came from. For a few candidates, check that the jumps are gone, with R on one
   smooth curve against size. B3's table lists what `scan_unconverged : drop` dropped. For a candidate
   you care about, its B2 row says why; a pair with too few sizes needs more `scan_lengths` or a
   smaller `pair_max_distance`.

9. **`mace_rattle`.** The first run with it relaxes B2's and C1's candidates again, because their
   starting structures are new. The number of steps per relaxation (in the workers' logs and
   `progress.txt`) should go up only a little. For a few interstitials, compare R with an earlier run:
   a larger R means the rattle let the interstitial leave a symmetric site.

10. **The screening cell (B3).** B3's table gives, for each size, how many candidates have converged
    by it, and what the rest would miss there. Before C2 starts, check that the chosen cell is where
    the cost (which grows as the cube of the number of atoms) and the misses balance for your host. A
    size up that takes in many more candidates, or misses much less, may be worth its cost, and a
    lower `screen_coverage` may save a lot for few misses. In the list of candidates screened in a
    cell smaller than they need, look at the largest misses in B2's table: R jumping between sizes
    means a different minimum in the smaller cell. C1's log says how many of these went deeper from
    their structure in their converged size. One that didn't, with a large miss, is screened in a cell
    that holds its relaxation back.

11. **Folding.** B3's tables show where A2.2 found the band edges, and which sizes fold all of their
    valleys (the `folds` column). CaO's conduction-band minimum is usually reported at X in PBE, which
    an odd multiple of the FCC primitive cell does not fold onto Γ. A cubic `transform`'s cells always
    fold it.

12. **Duplicates (B3).** B3's log and table in `B_candidates/summary.txt` say how many candidates
    relaxed into the same structure as another, and how many native pairs relaxed back into the
    perfect crystal, naming for each duplicate the candidate kept in its place. Look at a few
    pairs, from B2's relaxations in `B_candidates/mace/`, to confirm that they really are the same
    structure. A note in the log says if some of B2's relaxed structures couldn't be read; those
    candidates weren't checked. Without pymatgen, B3 can only find duplicates whose atoms line up
    one for one, so it will find few.

**Phase C**

13. **The `.bands` reader (C2).** For a spin-polarised run, the number of electrons in each spin
    channel is taken from the file's header when CASTEP gives one number per channel, and otherwise
    from the Fermi energy. Compare the gap levels of one run (`screen` in `C_screen/results.json`) with
    its `.bands` file. The band carriers use the total electron count, so they don't depend on this.
    Check one run that C3 lists as in a band against its `.castep` file: its Fermi energy should be at
    the host's band edge, and its spin spread thinly over many atoms.

14. **The starting spin (C2).** Each run starts from a triplet, or a doublet for an odd electron
    count, with `SPIN=` on the dopant. With `fix_occupancy : false` (smearing), CASTEP holds the spin
    only for its first `spin_fix` SCF cycles (10 by default) and then lets it relax, so a defect whose
    ground state is a singlet can still end there. With `fix_occupancy : true`, the spin is never
    freed, so every state with an even number of electrons would stay a triplet.

15. **Gap levels (C2 to C9).** The screening compares the defect levels with the host's band edges at
    the same settings, without potential alignment. That is fine for sorting candidates, but not for
    production levels, which come from E3.

16. **The level-less check** (`screen_levelless : neutral`). C2's log and table give how many
    candidates were level-less. On the first single points (`C_screen/jobs/levelless`), check that
    `edge_states.json` has a participation number `P` for each. A missing one means the
    `.pdos_weights` file wasn't read, and that candidate got all its charge states. Look at a few
    level-less candidates you know: an isovalent substitution such as Sr_Ca should be one, and an
    NV-like X_Ca + V_O should not.

17. **C3's band-state test** (`distort_charges : relevant`). Run `--until C3` first. In
    `C_screen/jobs/filter/` (for CaO:Sb, `d001_qm1_bw` is the single point of d001's −1 state), check
    that each single point wrote a `.pdos_weights` file. C3's table of band states should give the
    carriers a spread that makes sense: a few atoms to a few tens for a carrier on the defect, and a
    good part of the cell for a free one. If every carrier looks spread out, or none does, the file was
    read wrongly (see check 22).

18. **The local enhancement** (`local_rule`). With the default rule, C3's band-state table and C9's
    table give the enhancement beside the participation number, from runs you already have. First
    check that the weights land on the right atoms in a real file: a level you know is on the defect
    (Sb_Ca + V_O in its −1 state, say) should score near the largest possible value (1 over the
    region's share of the cell's atoms), and host-like bands near 1. If known defect levels score near
    1, CASTEP numbers its species differently from the order assumed (increasing atomic number). Then
    look at where the two measures disagree on defects you know (a band state the participation
    number leaves out that scores 3 or more, or a level it keeps that scores near 1), before setting
    `local_rule : either` and a `local_enhancement` for your cells.

19. **C3's cut across a dopant's sites** (with competing phases). In C3's table, look at the
    `above site` and `least E_f` columns for defects you know, such as Sb_Ca + V_O in CaO:Sb. The
    screening settings can put formation energies some tenths of an eV off. Once phase E has run,
    compare A3.2's chemical potentials with E1.2's, and a survivor's least formation energy with E3's.
    If a defect you expect is dropped, raise `site_margin`; C3 runs again and reuses its jobs.

20. **C4 and C5 in the screening cell.** Stop after C3 (`--until C3`) to count the survivors first.
    Then stop after C4 (`--until C4`). Its table in `C_screen/summary.txt` lists each defect's lowest
    MACE minima, with how many relaxations ended in each and from which charge states and distortions,
    so you can look at the structures C5 will start from (`C_screen/structures/distortions/`) before
    it relaxes each one in every charge state. The times in C4's MACE jobs
    (`C_screen/jobs/mace_distort/`) tell you what `%block runner_distort` needs. After C5
    (`--until C5`), its ranking shows whether a MACE minimum beat the screened structure in each charge
    state, which runs ended in the same structure, and which failed (and how low they got first).
    `C_screen/results.json` shows which charge states still leave an electron or hole in a band.

21. **C7's spread.** Run `--until C7` and read its table in `C_screen/summary.txt`. In the first
    size's folder (`C_screen/jobs/spread/<size>/`), check in a `.castep` file that CASTEP used the
    2×2×2 grid without Γ (no `0 0 0` in its k-point list), and that it wrote a `.pdos_weights` file
    with weights at every k-point. C7 says "not measured" for a run where it didn't. Look at the dry
    runs' memory too: k-points cost more than C2's Γ-only runs, and `%block runner_spread` can allow
    for that. A level that "crosses a host band" at some k-points is usually one near a band edge. A
    level that spreads in every size of the ladder sets the electronic cell at the largest size (C7
    warns you), and a longer `scan_lengths` gives bigger sizes to try. C8's line then gives the cell
    and why.

22. **C9's excited states.** Before relying on C9, run one defect, for example with
    `%block defects` holding `Sb_Ca + Vac_O  all  q=-1`, and `--until C9`. In
    `C_screen/jobs/excite_gs/`, check that CASTEP wrote a `.pdos_weights` file, and that C9's table of
    levels gives the defect's levels a small participation number (a few atoms) and the host's bands a
    large one. If every band looks localised, or none does, the file was read wrongly (the reader tries
    both byte orders). In `C_screen/jobs/excite/`, check that the `.castep` file shows CASTEP applying
    the constraints to the two bands named in the `.param`, and that the excited state relaxed (or set
    `excite_relax : false` if CASTEP won't relax it). The ZPL in `C_screen/summary.txt` should be near
    ADAQ's 0.53 eV for Sb_Ca + V_O in its −1 state. ADAQ used VASP with PAW potentials, so expect some
    difference. If the SCF won't converge with the constraints, try `deltascf_smearing : 0.01`, or more
    `nextra_bands`, in `%block excite_overrides`.

23. **C10's finite-size test** (`validate`). In the first relaxation's `.castep` file
    (`C_screen/jobs/validate/`), check that CASTEP printed a "Stress Tensor" block for the final
    structure (C10 reads the last one), and that the pristine single points did too ("Symmetrised
    Stress Tensor"). Then check in `C_screen/summary.txt` that `fit worst` is a few meV. If it isn't,
    the sizes above the screening cell aren't yet on a $1/N$ line, and you need more `validate_sizes`
    (or a longer `scan_lengths`) before the verdicts mean anything.

**Phases D and F**

24. **D2's k-points.** D2's table says which excitations ran at the production k-points and which
    fell back to Γ, and why. For one that ran with k-points, check in its `.castep` file that the
    constrained occupations were applied at every k-point.

25. **F1 and F2.** F1's misfit column should be a few meV. A large misfit, or $\hbar\omega_g$ far
    from $\hbar\omega_e$, means the equal-mode approximation is poor for that excitation. Look at the
    points in `<excitation>_ccd.dat`, and check in the ΔSCF runs at the ends of the path that the same
    bands were constrained. For F2, try a smaller `lineshape_length` first to time the phonon job, and
    check the model's test error and its imaginary modes in F2's table.

**Packs and arrays**

26. **Packs** (`pack`, `dryrun_pack`). The mock Slurm doesn't check what a pack's job script asks for.
    On the first packed step, look at a `jobs/<step>/packs/pack_NNN/job.sh` (or `dryrun_NNN`), and check
    with `sacct -j <job id> --format=JobID,JobName,NTasks,AllocCPUS,Start,End,MaxRSS` that its job steps
    ran side by side, each with its own processes. On Cirrus, also check that the steps were allowed
    their `--mem-per-cpu`. If Slurm refused it, each job's `slurm-<id>.out` says so. If the steps ran
    one after another (see their Start times in `sacct`), their memory didn't fit in the pack's at once.

27. **Job arrays** (`array`). On the first array, look at `packs/array_NNN/job.sh` and `tasks.txt` in
    the step's jobs folder. Check with `squeue -r -u $USER` that its tasks are queued as
    `<array job id>_<task>`, and afterwards that each task's `slurm-<array job id>_<task>.out` and
    `.castep` are in its own job's folder. If `sbatch` refuses the array, because of a limit on the jobs
    you may queue or an array bigger than the site allows, lower `array` and `max_jobs`. With `pack`
    too, the script is `packs/pack_array_NNN/job.sh`. Check that each task ran its jobs side by side on
    one node, each within its memory
    (`sacct -j <array job id>_<task> -o JobID,NodeList,NCPUS,MaxRSS,Elapsed` lists a step for each job),
    and that each job's `slurm-<array job id>_<task>.out` shows no `srun` errors.
