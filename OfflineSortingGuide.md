# Offline Sorting Guide

Run Live Spike Sorter (LSS) on a recording you already have. A SpikeGLX simulated probe replays the `.ap.bin`, so the pipeline runs as it would on the rig, with no hardware attached.

- [Part A: Machine setup](#part-a-machine-setup) (once per machine)
- [Part B: Launching LSS](#part-b-launching-lss)
- [Part C: Launcher configuration](#part-c-launcher-configuration)
- [Part D: Output](#part-d-output)

## Part A: Machine setup

You do not need Visual Studio, the CUDA toolkit, or cuDNN unless you build LSS from source

**1. Check the GPU.** LSS needs Windows 10/11 and an NVIDIA GPU with compute capability 7.5 to 8.9 with driver 522.06 or newer. `nvidia-smi` shows both.

**2. Clone the repo and create the Python environment.** You can use [Miniforge](https://github.com/conda-forge/miniforge) (or any conda distribution). In your conda prompt:

```
git clone https://github.com/MShreyasStanford/LiveSpikeSorter.git
cd LiveSpikeSorter
conda env create -f environment.yml
```

**3. Download LSS.** Extract the files in [`LiveSpikeSorter-win64.zip`](https://github.com/MShreyasStanford/LiveSpikeSorter/releases/download/main-build/LiveSpikeSorter-win64.zip) directly into `<repo>\bin\prebuilt\`, so that you have the following file structure
```
<repo>/
├── ...
├── bin/
│   ├── prebuilt/
│   │   ├── .gitkeep
│   │   ├── libgcc_s_seh-1.dll      <- New
│   │   ├── libstdc++-6.dll         <- New
│   │   ├── libwinpthread-1.dll     <- New
│   │   ├── LICENSE                 <- New
│   │   ├── LiveSpikeSorter.exe     <- New
│   │   └── SglxApi.dll             <- New
│   └── build/
│       └── .gitkeep
└── ...
```

**4. Install SpikeGLX.** Download the latest release of [SpikeGLX](https://billkarsh.github.io/SpikeGLX/). Use the executable with `NISIM` for offline replay, since it needs no NI drivers.

## Part B: Launching LSS

### B1. Prepare a session folder

Create one folder per session. This is your `BASE_PATH`. Conventionally: `C:\Users\<you>\LSSExperiments\MM_DD_YY`

```
BASE_PATH\                  
├── <run>_g0\               your recording
│   └── <run>_g0_imec0\
│       ├── <run>_g0_t0.imec0.ap.bin
│       └── <run>_g0_t0.imec0.ap.meta
├── lss_training\           Kilosort output             (created by Kilosort)
├── lss_input\              templates the sorter loads  (created by the launcher)
├── cuda_output\            sorted spikes               (created by the launcher)
└── decoder_input\          decoder folder              (created by the launcher)
```

Keep the `.ap.bin` and `.ap.meta` together. SpikeGLX needs both in the same folder.

### B2. Start SpikeGLX and replay the recording

1. Launch the NISIM executable and open **File > New Acquisition**.
2. Add a SIM slot (40 or 41) in the **Configure Slots** dialog.
3. In the **Simulated Probes** dialog, add your `.ap.bin`, give it an address (e.g. slot 40, port 1, dock 1), and tick Enable.
4. Enable the same slot, port and dock in the probe table, then click **Detect**.
5. Click **Verify | Save**, then **Run**. Traces should scroll in the graph window.
6. Open **Options > Command Server Settings**, tick Enable, and set the address to `127.0.0.1` if LSS is on the same machine (otherwise click **My Address**). Leave the port at its default, 4142.

Leave SpikeGLX running.

### B3. Configure and run the launcher

```
conda activate lss
lss
```

For this first run, change only these fields and leave the rest as default:

| Field | Value |
| :--- | :--- |
| SGLX Host / SGLX Port | The address and port from B2 |
| Probe (imecN) | `0` for a single simulated probe |
| Rerun Kilosort4 | Ticked |
| Recording binary file | Your `.ap.bin` |
| Recording metadata file | The matching `.ap.meta` |
| Channel map file | Your probe's channel map |
| Kilosort Output Directory | `<BASE_PATH>\lss_training` |
| BASE_PATH | Your session folder |

Press **Finish**. Kilosort4 runs first, for about the duration of the recording. The launcher then builds `lss_input\` and starts live sorting. From here on out when relaunching you can untick **Rerun Kilosort4** as the launcher will reuse `BASE_PATH\lss_input\`.


## Part C: Launcher configuration

### C1. Shared settings

These apply to every sorter.

| Field | Default | What to enter |
| :--- | :--- | :--- |
| Number of sorters | 1 | One per probe. **Each sorter needs its own GPU.** |
| SGLX Host / Port | `127.0.0.1` / `4142` | SpikeGLX Command Server address |
| Real-time drift correction | On | On: estimates drift live and updates the correction. Off: uses the fixed correction from training. |
| Window (s) | 10 | Data used per drift estimate. Longer is more robust but slower to react. |
| Max shift (um) | 50 | Limit on estimated shift |
| Retrain threshold (um) | 50 | Drift at which LSS *suggests* retraining. |
| Stream spikes over UDP | Off | Sends every spike to another program ([example receiver](src/Python/lss_receiver.py)) |
| host:port | `127.0.0.1:9100` | Address of that program |
| Max lag (ms, 0 = skip) | 0 | 0: if LSS falls behind, skip to the newest data. Above 0: catch up, and skip only once more than this far behind. |
| Small skip | Off | Only used if Max lag > 0. On: skip just enough to return to the limit. Off: skip to the newest data. |

### C2. Sorter settings

Each sorter has its own tab.

| Field | What to enter |
| :--- | :--- |
| Probe (imecN) | The probe number **in the current SpikeGLX run**. A file named `imec1` replayed as the only probe is usually `0`;  |
| Rerun Kilosort4 | To create templates. Untick to reuse `lss_input\`. |
| Kilosort Output Directory | Normally `<BASE_PATH>\lss_training`.
| BASE_PATH | Session folder |

### C3. Kilosort settings

Shown when Rerun Kilosort4 is ticked.

| Field | What to enter |
| :--- | :--- |
| Recording binary file | The `.ap.bin` to train on. 10–20 minutes is recommended. |
| Recording metadata file | The `.ap.meta` from the same recording |
| Channel map file | Kilosort `.mat`, `.prb` or `.json` matching the recorded sites |
| Median reference | `Global` is Kilosort's default. |
| Block size | Channels per group. |

### C4. Template filtering

Optional, for slower GPUs or to focus on one part of the probe. 

| Field | Default | What to enter |
| :--- | :--- | :--- |
| Max templates | 0 (all) | Keep the N templates with the most training spikes |
| Channel range | Blank (all) | Keep templates whose largest channel is in this range, e.g. `100-150` (inclusive) |

### C5. SDM (Stimulus Display Machine)

Optional

| Field | What to enter |
| :--- | :--- |
| SDM IP Address / Port Number | The machine receiving the packets |
| Subset | Comma-separated `template_id`s to use. Blank = all. |
| Trigger bin (ms) | Length of each time bin (default 100). |
| Processor | `zscore`: firing-rate trigger. `logreg`: decoder trained on an earlier session. `bincounts`: spike counts over TCP; needs a receiver. `closedloop`: FS/RS trigger, which sets Subset itself. |

For `logreg`, **Training spikes file** is an earlier session's `cuda_output\spikeOutput.txt`, and **Training event file** has one `sample_time label` pair per line.

## Part D: Output

Spikes are written continuously to `BASE_PATH\cuda_output\spikeOutput.txt`, one per line:

```
sample_time,template_id,amplitude,y_position
30028732,14,1.0635,1040.57
```

- `sample_time`: SpikeGLX stream sample
- `template_id`: final cluster index
- `y_position`: estimated depth along the probe (um)

