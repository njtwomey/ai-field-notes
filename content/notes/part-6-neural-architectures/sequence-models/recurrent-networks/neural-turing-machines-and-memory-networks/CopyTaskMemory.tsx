import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { copyTaskTrace } from '../_shared/memory'

/** Memory slots and bits per slot. */
const SLOTS = 16
const WIDTH = 6
const SLOT_AXIS = Array.from({ length: SLOTS }, (_, i) => i)
const BIT_AXIS = Array.from({ length: WIDTH }, (_, j) => j + 1)

const bitsOf = (v: readonly number[]) => v.map((x) => (x > 0.5 ? '1' : '0')).join('')

/**
 * The copy task through neural Turing machine addressing, stepped: the write head writes each input into the next slot,
 * then the read head finds the first input by content and walks forward by location.
 */
export function CopyTaskMemory() {
  const t = useTokens()
  const { values, set } = useParams({ length: 6, blur: 0.1, gamma: 2, beta: 20 })
  const { length, blur, gamma, beta } = values

  const { steps } = useMemo(
    () => copyTaskTrace({ length, slots: SLOTS, width: WIDTH, blur, gamma, beta, seed: 3 }),
    [length, blur, gamma, beta],
  )
  const playback = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [steps, pause, seek])
  const frame = Math.min(playback.frame, steps.length - 1)
  const current = steps[frame]

  // Weighting of the head used at each step, one row per step (row 0 at the bottom = step 1); later steps are empty.
  const weightRows = useMemo(
    () => steps.slice(1).map((s, k) => (k + 1 <= frame ? s.weights : SLOT_AXIS.map(() => Number.NaN))),
    [steps, frame],
  )
  const stepAxis = useMemo(() => Array.from({ length: 2 * length }, (_, k) => k + 1), [length])

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(weightRows, {
            x: SLOT_AXIS,
            y: stepAxis,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'head weighting',
            cellText: (v, row, col) => `step ${row + 1}, slot ${col}: ${formatNumber(v)}`,
          }),
          lines([
            {
              name: 'writes below, reads above',
              x: [-0.5, SLOTS - 0.5],
              y: [length + 0.5, length + 0.5],
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'memory slot', limits: [-0.5, SLOTS - 0.5], ticks: { interval: 1 } },
          y: { label: 'step (writes, then reads)', limits: [0.5, 2 * length + 0.5] },
        },
      ),
    [weightRows, stepAxis, length, t],
  )

  const memoryRows = useMemo(() => BIT_AXIS.map((_, j) => (current?.memory ?? []).map((row) => row[j] ?? 0)), [current])
  const buildMemory = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(memoryRows, {
            x: SLOT_AXIS,
            y: BIT_AXIS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'memory $M_{ij}$',
            cellText: (v, row, col) => `slot ${col}, bit ${row + 1}: ${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'memory slot', limits: [-0.5, SLOTS - 0.5], ticks: { interval: 1 } },
          y: { label: 'bit', limits: [0.5, WIDTH + 0.5], ticks: { interval: 1 } },
        },
      ),
    [memoryRows],
  )

  const reads = steps.slice(length + 1, Math.max(length + 1, frame + 1))
  const errors = reads.reduce(
    (e, s) => e + (s.readVector ?? []).filter((v, j) => (v > 0.5 ? 1 : 0) !== (s.target?.[j] ?? 0)).length,
    0,
  )
  const peak = current ? Math.max(...current.weights) : 0
  const phase =
    current?.phase === 'write'
      ? `write ${frame} of ${length}`
      : current?.phase === 'read'
        ? `read ${frame - length} of ${length}`
        : 'empty memory'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Copying through an addressable memory"
      playback={playback}
      caption={`A neural Turing machine's heads on the copy task, with the controller's outputs set by hand rather than learned. The input is ${length} random ${WIDTH}-bit vectors. Each write step shifts the write weighting one slot to the right by circular convolution with a kernel that puts weight $1 - 2b$ on the intended shift and $b$ on each neighbour, sharpens it by the power $\\gamma$, then erases and writes the input where the weight sits. The first read step looks up the first input by content: cosine similarity with every slot, scaled by $\\beta$ and passed through a softmax. Later reads shift that weighting one slot at a time. The upper chart stacks the weighting of every step so far; the lower chart is the memory after the current step. Set $\\gamma$ to 1 to see the blur spread the weighting at every shift until reads mix neighbouring slots and bits come back wrong; lower $\\beta$ towards 1 to see the content lookup spread over several similar slots, which sharpening then narrows again over the next few reads.`}
      controls={
        <>
          <NumberField
            label="vectors to copy"
            value={length}
            onChange={(v) => set({ length: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="shift blur $b$"
            value={blur}
            onChange={(v) => set({ blur: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="sharpening $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="key strength $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0}
            max={50}
            step={1}
          />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(v) => (v === 0 ? 'start' : v <= length ? `w${v}` : `r${v - length}`)}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: phase },
        { label: 'largest weight', value: formatNumber(peak) },
        ...(current?.phase === 'write' ? [{ label: 'written', value: bitsOf(current.target ?? []) }] : []),
        ...(current?.phase === 'read'
          ? [
              { label: 'read (thresholded at 0.5)', value: bitsOf(current.readVector ?? []) },
              { label: 'target', value: bitsOf(current.target ?? []) },
            ]
          : []),
        { label: 'bit errors so far', value: `${errors} of ${reads.length * WIDTH}` },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={buildWeights} />
        <ResponsiveChart aspect={720 / 170} narrowAspect={2} build={buildMemory} />
      </div>
    </FigureFrame>
  )
}
