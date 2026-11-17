# Hybrid Residual Dynamics Experiment Plan

This plan is for collecting real trajectories to train a neural residual model
on top of the MicroPush physics simulator.

## Automation Workflow

Generate open-loop action protocols:

```bash
cd magnetoacoustic-microrobotic-system
PYTHONPATH=. python scripts/generate_experiment_protocols.py \
  --output-dir action_data/residual_protocols \
  --fps 24
```

Each generated workbook contains:

- `Sheet1`: legacy action columns compatible with the older Excel action player.
- `Protocol Actions`: the same action rows plus time, state, segment, protocol,
  and motion-heading metadata.
- `Segments`: start/end frames for every segment.
- `Metadata`: protocol purpose, scene setup, and coordinate conventions.

The generated protocols cover robot drift, free motion, stop-go response,
cell passive drift, predefined curves, and open-loop multi-cell threading. Use
the existing closed-loop push/hex workflows for single-cell and multi-cell push
trials, because those require visual feedback.

In the GUI, load a generated workbook with `Load Protocol`, start video/data
recording, then press `Run Protocol`. The player applies one action row per
camera frame and records the protocol `State` into the workbook.

## What To Record

For every episode, save synchronized video and workbook data:

- Frame index and timestamp.
- Robot position, velocity, acceleration, area, blur, `pixel2um`, and `State`.
- Each cell position, velocity, area, blur, `pixel2um`, and `State`.
- Magnetic/action command: `Bx`, `By`, `Bz`, `Alpha`, `Gamma`, rolling frequency,
  `Psi`, acoustic frequency, sensor fields if available, and `State`.
- `Protocol` and `Segment` columns, when running a generated protocol.
- Metadata: protocol name, sample/batch ID, objective, fps, exposure, medium,
  date, operator, and any manual intervention.

Do not delete failed or messy episodes. Mark them in metadata; they are useful
for robust dynamics learning.

## Required Experiment Blocks

1. Robot/static drift
   - Robot tracked, frequency zero, no intentional movement.
   - Optional: repeat with cells present but robot far from cells.
   - Goal: estimate tracking noise, stage drift, and false residuals.

2. Robot free motion without cells
   - Straight headings in 8 directions.
   - Frequencies: 2, 4, 6, 8, 10, 12, 15 Hz.
   - Curves: circle, square, figure-eight, raster.
   - Stop-go-stop pulses at several frequencies.
   - Goal: speed-frequency map, heading bias, actuation lag, local field variation.

3. Cell passive drift
   - Cells tracked with no robot command.
   - Repeat in different field-of-view locations and densities.
   - Goal: passive drift and Brownian/tracking baseline for cells.

4. Single-cell pushing
   - Approach from 8 directions.
   - Frequencies: 4, 6, 8, 10, 12, 15 Hz.
   - Initial gaps: contact/near-contact, about 2 um, 5 um, 8 um, 12 um.
   - Include centered pushes, lateral-offset pushes, leave/reverse, and failed
     approaches.
   - Goal: near-field coupling, contact/friction, suction/drag, release dynamics.

5. Multi-cell threading and pushing
   - Robot passes through sparse and dense cell scenes without a selected target.
   - Robot pushes one cell near distractor cells.
   - Push into two-cell and three-cell chains.
   - Break small clusters apart.
   - Goal: cell-cell coupling, crowding, occlusion-prone contact, planning edge cases.

6. Transfer repeats
   - Repeat a subset across different days, robot/cell batches, objective settings,
     and field-of-view locations.
   - Keep entire days/batches held out for validation/test.

## Data Volume

Pilot dataset:

- 30 to 60 minutes total video.
- Roughly 40k to 80k frame transitions at 20-30 Hz.
- Enough to validate tracking, labels, and one-step residual quality.

First useful GNN dataset:

- 2 to 4 hours total video.
- Roughly 150k to 350k transitions.
- Balance: 10 percent drift, 20 percent free motion, 10 percent passive cells,
  35 percent single-cell pushing, 20 percent multi-cell interaction, 5 percent
  failures/recovery.

Transfer-quality dataset:

- 8 to 12 hours total video across days/batches.
- Roughly 0.7M to 1.2M transitions.
- Split by episode/day/batch, never by random frame.

## Practical Notes

- Insert short zero-frequency windows before and after each motion block.
- Record at least one calibration/grid scale check per session.
- Keep cells and robot visible when possible; if an object leaves view, keep
  recording and let the later dataset builder mask missing nodes.
- For open-loop workbooks, verify the first minute at low frequency before
  increasing frequency or using dense cells.
- For closed-loop push trials, use the existing AGP/hex batch workflow and let
  the current recorder write `approach`, `push`, and `leave` states.
