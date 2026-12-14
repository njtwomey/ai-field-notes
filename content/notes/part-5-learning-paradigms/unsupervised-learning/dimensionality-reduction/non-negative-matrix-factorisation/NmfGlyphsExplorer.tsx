import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, type Layer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { initialNmfFactors, nmfAlgorithm, pca, type NmfLoss, type NmfSolver } from 'omai-engine/decomposition'
import { keyFromPath } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'
import { strokeGlyphs } from '../_shared/synthetic'

const SOLVERS: { value: 'mu-f' | 'mu-kl' | 'hals'; label: string; solver: NmfSolver; loss: NmfLoss }[] = [
  { value: 'mu-f', label: 'multiplicative, squared error', solver: 'mu', loss: 'frobenius' },
  { value: 'mu-kl', label: 'multiplicative, KL divergence', solver: 'mu', loss: 'kullback-leibler' },
  { value: 'hals', label: 'HALS (hierarchical ALS), squared error', solver: 'hals', loss: 'frobenius' },
]
type SolverKey = (typeof SOLVERS)[number]['value']
const SOLVER_OPTIONS = SOLVERS.map((s) => ({ value: s.value, label: s.label }))

const SIZE = 7
const N = 200
/** Panels per row of images, and the distance between their left edges (one blank column between them). */
const PANELS = 8
const PITCH = SIZE + 1

/** A size x size image from a flat row, top row first, as heatmap rows (row 0 at the bottom of the plot). */
const image = (v: ArrayLike<number>, offset: number, size: number) =>
  Array.from({ length: size }, (_, r) => Array.from({ length: size }, (_, c) => v[offset + (size - 1 - r) * size + c]))

/**
 * One row of up to eight small images side by side, as one grid with blank (NaN) columns between them, plus the title
 * of each image above it.
 */
function imageRow(
  images: number[][][],
  titles: (string | undefined)[],
  colours: { ramp: readonly string[]; range: [number, number]; centre?: number },
  ink: string,
): Layer[] {
  const width = PANELS * PITCH - 1
  const z = Array.from({ length: SIZE }, (_, r) =>
    Array.from({ length: width }, (_, c) => {
      const k = Math.floor(c / PITCH)
      const col = c % PITCH
      return col < SIZE && k < images.length ? images[k][r][col] : Number.NaN
    }),
  )
  const named = titles.flatMap((t, k) => (t === undefined ? [] : [{ t, x: k * PITCH }]))
  return [
    heatmap(z, { x: [0, width - 1], y: [0, SIZE - 1], smooth: 'cells', colourBar: false, ...colours }),
    points([
      {
        x: named.map((p) => p.x - 0.5),
        y: named.map(() => SIZE - 0.2),
        labels: named.map((p) => p.t),
        symbol: 'none',
        labelColour: ink,
        labelOffset: [0, -6],
      },
    ]),
  ]
}

/** Whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): [number, number] {
  const positive = values.filter((v) => Number.isFinite(v) && v > 0)
  if (positive.length === 0) return [0.1, 1]
  const lo = Math.floor(Math.log10(Math.min(...positive)))
  const hi = Math.ceil(Math.log10(Math.max(...positive)))
  return [10 ** lo, 10 ** (hi === lo ? hi + 1 : hi)]
}

export function NmfGlyphsExplorer() {
  const [p, setP] = useState(0.3)
  const [noise, setNoise] = useState(0.05)
  const [seed, setSeed] = useState(0)
  const [solverKey, setSolverKey] = useState<SolverKey>('mu-f')
  const [rank, setRank] = useState(8)
  const [sweeps, setSweeps] = useState(150)
  const tk = useTokens()

  const run = useMemo(() => {
    const x = strokeGlyphs(seed, { n: N, p, noise, size: SIZE })
    const s = SOLVERS.find((v) => v.value === solverKey) ?? SOLVERS[0]
    const start = initialNmfFactors(
      x,
      { nComponents: rank, init: 'random', wInit: null, hInit: null },
      keyFromPath(0, 'nmf', seed),
    )
    // Every sweep's state (tol 0: never stop early). omai's error is the Frobenius norm ‖X − WH‖ (or √(2 KL)), so
    // ½ error² is the objective: ½‖X − WH‖² or the KL divergence.
    const steps = Array.from(
      iterate(nmfAlgorithm(x, start.w, start.h, { solver: s.solver, loss: s.loss, tol: 0 }), { maxSteps: sweeps }),
      ({ t, state }) => ({ t, objective: 0.5 * state.error ** 2, H: Float64Array.from(state.h.flat()) }),
    )
    const P = pca.with({ nComponents: rank }).fit({ x }).params.components
    return { steps, examples: x.slice(0, 6).flat(), pca: Float64Array.from(P.flat()) }
  }, [p, noise, seed, solverKey, rank, sweeps])

  // The walk-through opens on the last sweep, and goes there again when the number of sweeps changes.
  const walk = usePlayback(run.steps.length, { fps: 60 })
  const { seek } = walk
  const sweepsSeen = useRef(-1)
  useEffect(() => {
    if (sweepsSeen.current === sweeps) return
    sweepsSeen.current = sweeps
    seek(sweeps)
  }, [sweeps, seek])
  const currentStep = Math.min(walk.frame, run.steps.length - 1)
  const now = run.steps[currentStep]

  const shown = Math.min(rank, PANELS)
  const glyphRow = useMemo(
    () =>
      imageRow(
        Array.from({ length: 6 }, (_, k) => image(run.examples, k * SIZE * SIZE, SIZE)),
        Array.from({ length: PANELS }, (_, k) => (k < 6 ? `glyph ${k + 1}` : undefined)),
        { ramp: palette.sequential, range: [0, 1] },
        tk.fgSecondary,
      ),
    [run, tk],
  )
  const partRow = useMemo(() => {
    const partMax = Math.max(1e-9, ...now.H)
    const scaled = now.H.map((v) => v / partMax)
    return imageRow(
      Array.from({ length: shown }, (_, k) => image(scaled, k * SIZE * SIZE, SIZE)),
      Array.from({ length: PANELS }, (_, k) => (k < shown ? `NMF part ${k + 1}` : undefined)),
      { ramp: palette.sequential, range: [0, 1] },
      tk.fgSecondary,
    )
  }, [now, shown, tk])
  const pcaRow = useMemo(() => {
    const pcaMax = Math.max(1e-9, ...Array.from(run.pca, Math.abs))
    return imageRow(
      Array.from({ length: shown }, (_, k) => image(run.pca, k * SIZE * SIZE, SIZE)),
      Array.from({ length: PANELS }, (_, k) => (k < shown ? `PC ${k + 1}` : undefined)),
      {
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
        range: [-pcaMax, pcaMax],
        centre: 0,
      },
      tk.fgSecondary,
    )
  }, [run, shown, tk])

  const buildRow = useCallback(
    (layers: Layer[]) => (fig: Figure) =>
      cartesian(layers, {
        // No axes are drawn, so the figure keeps no padding for them: the images fill the chart (with the axis
        // padding the plot box was a strip a few pixels tall and each image about 20 px across).
        figure: { ...fig, padding: { top: 0, right: 0, bottom: 0, left: 0 } },
        aspect: 'equal',
        legend: false,
        tooltip: false,
        x: { show: false, splitLine: false, limits: [-0.5, PANELS * PITCH - 1.5] },
        y: { show: false, splitLine: false, limits: [-0.5, SIZE + 0.9] },
      }),
    [],
  )
  const buildGlyphs = useMemo(() => buildRow(glyphRow), [buildRow, glyphRow])
  const buildParts = useMemo(() => buildRow(partRow), [buildRow, partRow])
  const buildPcs = useMemo(() => buildRow(pcaRow), [buildRow, pcaRow])

  const objectiveRange = useHeldRange(
    decades(run.steps.map((s) => s.objective)),
    `${p}-${noise}-${seed}-${solverKey}-${rank}`,
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'objective',
              x: run.steps.map((s) => s.t),
              y: run.steps.map((s) => s.objective),
              colour: tk.tab0,
              width: 2,
            },
          ]),
          points([
            { name: 'current sweep', x: [now.t], y: [now.objective], colour: tk.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        {
          figure: fig,
          title: 'Optimisation objective across sweeps',
          x: { label: 'sweep', limits: [0, Math.max(1, sweeps)] },
          y: { label: 'objective', scale: 'log', limits: objectiveRange },
        },
      ),
    [run, now, sweeps, objectiveRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="NMF recovers additive parts (strokes); PCA learns signed global blends"
      purpose="Non-negativity prevents cancellation: because each glyph must be reconstructed purely by addition, NMF decomposes images into constituent strokes; PCA's orthogonal eigenvectors allow arbitrary positive and negative weights, producing global signed patterns."
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Data generation" columns={3}>
            <NumberField
              label="stroke probability $p$"
              value={p}
              onChange={setP}
              min={0.1}
              max={0.7}
              step={0.05}
              ladder={[0.2, 0.3, 0.4, 0.5]}
            />
            <NumberField
              label="noise sd"
              value={noise}
              onChange={setNoise}
              min={0}
              max={0.2}
              step={0.02}
              ladder={[0, 0.05, 0.1]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={setSeed}
              min={0}
              max={20}
              step={1}
              integer
              ladder={[0, 1, 2, 5]}
            />
          </ControlPanel>
          <ControlPanel title="2 · Factorisation model" columns={3}>
            <Select label="solver algorithm" value={solverKey} onChange={setSolverKey} options={SOLVER_OPTIONS} />
            <NumberField
              label="rank $k$ (number of parts)"
              value={rank}
              onChange={setRank}
              min={2}
              max={16}
              step={1}
              integer
              ladder={[4, 6, 8, 12]}
            />
            <NumberField
              label="sweeps"
              value={sweeps}
              onChange={setSweeps}
              min={20}
              max={500}
              step={20}
              integer
              ladder={[50, 100, 150, 300]}
            />
          </ControlPanel>
          <ControlPanel title="3 · Sweep progression">
            <Player controller={walk} stamp={(k) => `sweep ${k}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'sweep', value: `${now.t} of ${run.steps.length - 1}` },
        { label: 'objective value', value: now.objective.toFixed(4) },
        { label: 'basis rank k', value: String(rank) },
        { label: 'solver', value: solverKey },
      ]}
      caption="Row 1: six synthetic glyphs made of horizontal, vertical and diagonal strokes on a $7 \times 7$ pixel grid. Row 2: the parts (rows of $H$) NMF has found at the current sweep, up to eight; the figure opens on the last sweep, and playing from sweep 0 shows diffuse noise sharpen into single strokes. Row 3: the principal components of PCA (red positive, blue negative), which overlay opposing strokes to minimise the squared error over the whole image. Bottom: the factorisation objective over the sweeps on a log axis (blue), which decreases at every sweep, with the current sweep as an ink diamond."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={(PANELS * PITCH) / (SIZE + 1.6)} build={buildGlyphs} />
        <ResponsiveChart aspect={(PANELS * PITCH) / (SIZE + 1.6)} build={buildParts} />
        <ResponsiveChart aspect={(PANELS * PITCH) / (SIZE + 1.6)} build={buildPcs} />
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.5} build={buildObjective} />
      </div>
    </FigureFrame>
  )
}
