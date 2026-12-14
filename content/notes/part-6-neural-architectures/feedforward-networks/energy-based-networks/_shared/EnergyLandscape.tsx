import { Shuffle } from 'lucide-react'
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import palette from '@design/palette.json'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'
import {
  codeOf,
  gray,
  grayInverse,
  hebbian,
  hopfieldEnergies,
  isFixedPoint,
  randomPattern,
  runAsync,
  spinsOf,
  stateAt,
  type Weights,
} from './spins'

/** Ten units: 2^10 = 1024 states, drawn as a 32 × 32 map. Columns code units 1–5 and rows units 6–10. */
const N = 10
const SIDE = 32
const AXIS = Array.from({ length: SIDE }, (_, i) => i)
const MAP_LIMITS: [number, number] = [-0.5, SIDE - 0.5]
const START_CONSTRAINT = chain(onGrid(1), inBox([0, SIDE - 1], [0, SIDE - 1]))

export type LandscapeScenario = 'ferromagnet' | 'hopfield-2' | 'hopfield-3' | 'spin-glass'

const SCENARIOS: { value: LandscapeScenario; label: string }[] = [
  { value: 'ferromagnet', label: 'ferromagnet' },
  { value: 'hopfield-2', label: 'Hopfield, 2 memories' },
  { value: 'hopfield-3', label: 'Hopfield, 3 memories' },
  { value: 'spin-glass', label: 'spin glass' },
]

type Network = { W: Weights; patterns: Int8Array[] }

/** Seeds chosen so each scenario shows its point: 3 memories with seed 4 leave spurious minima beside the memories. */
function network(scenario: LandscapeScenario): Network {
  if (scenario === 'ferromagnet') {
    const w = new Float64Array(N * N)
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (i !== j) w[i * N + j] = 1 / N
    return { W: { n: N, w }, patterns: [] }
  }
  if (scenario === 'spin-glass') {
    // Sherrington–Kirkpatrick couplings J_ij ~ N(0, 1/N), symmetric.
    const g = new Generator(3)
    const w = new Float64Array(N * N)
    for (let i = 0; i < N; i++)
      for (let j = i + 1; j < N; j++) w[i * N + j] = w[j * N + i] = item(g.normal([])) / Math.sqrt(N)
    return { W: { n: N, w }, patterns: [] }
  }
  const P = scenario === 'hopfield-2' ? 2 : 3
  const g = new Generator(keyFromPath(0, scenario === 'hopfield-2' ? 1 : 4))
  const patterns = Array.from({ length: P }, () => randomPattern(N, () => item(g.uniform([]))))
  return { W: hebbian(patterns, N), patterns }
}

/** Seeded uniform draws for the update order. */
function draws(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  return () => item(g.uniform([]))
}

/** Map cell (column, row) of a state: Gray-code positions, so neighbouring cells differ in one unit. */
const cellOf = (code: number): [number, number] => [grayInverse(code & 31), grayInverse(code >> 5)]
const codeAt = (col: number, row: number) => gray(col) | (gray(row) << 5)

const spinText = (s: ArrayLike<number>) => Array.from(s, (v) => (v > 0 ? '+' : '−')).join('')

const cellsOf = (codes: Iterable<number>) => {
  const cells = [...codes].map(cellOf)
  return { x: cells.map((c) => c[0]), y: cells.map((c) => c[1]) }
}

/**
 * Every state of a ten-unit network on one map, coloured by energy, with the network's fixed points marked. Drag the
 * start state anywhere and step through asynchronous updates one unit at a time.
 */
export function EnergyLandscape({ initial = 'hopfield-3' }: { initial?: LandscapeScenario }) {
  const tk = useTokens()
  const { values: p, set } = useParams({
    network: initial as LandscapeScenario,
    temperature: 0,
    seed: 1,
    // The start state's map cell, moved by its handle.
    col: 20,
    row: 9,
  })
  const { network: scenario, temperature, seed, col, row } = p
  const start = codeAt(col, row)

  const net = useMemo(() => network(scenario), [scenario])
  const energies = useMemo(() => {
    const states = Array.from({ length: 1 << N }, (_, c) => spinsOf(c, N))
    return Float64Array.from(hopfieldEnergies(net.W, states))
  }, [net])
  const fixed = useMemo(() => {
    const out: number[] = []
    for (let c = 0; c < 1 << N; c++) if (isFixedPoint(net.W, spinsOf(c, N))) out.push(c)
    return out
  }, [net])
  const surface = useMemo(() => {
    const z = AXIS.map((r) => AXIS.map((c) => energies[codeAt(c, r)]))
    let lo = Infinity
    let hi = -Infinity
    for (const v of energies) {
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
    return heatmap(z, { x: AXIS, y: AXIS, smooth: 'cells', ramp: palette.sequential, range: [lo, hi], label: 'E' })
  }, [energies])

  const memoryCodes = useMemo(() => new Set(net.patterns.map((q) => codeOf(q))), [net])
  const reversedCodes = useMemo(() => new Set(net.patterns.map((q) => codeOf(q.map((v) => -v)))), [net])

  const traj = useMemo(
    () => runAsync(net.W, spinsOf(start, N), draws(seed), { T: temperature, maxSweeps: temperature > 0 ? 30 : 20 }),
    [net, start, seed, temperature],
  )
  const total = traj.sites.length
  // The walk through the updates restarts at 0 for a new run.
  const pb = usePlayback(total + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [traj, pause, seek])
  const shown = Math.min(pb.frame, total)
  const go = (v: number) => seek(Math.max(0, Math.min(total, Math.round(v))))
  const spins = useMemo(() => stateAt(traj, shown), [traj, shown])

  // The visited states in order, one point per change of state.
  const path = useMemo(() => {
    const s = Int8Array.from(traj.start)
    const cells = [cellOf(codeOf(s))]
    for (let k = 0; k < shown; k++)
      if (traj.flipped[k]) {
        s[traj.sites[k]] = -s[traj.sites[k]]
        cells.push(cellOf(codeOf(s)))
      }
    return { x: cells.map((c) => c[0]), y: cells.map((c) => c[1]) }
  }, [traj, shown])

  const code = codeOf(spins)
  const here = cellOf(code)
  const markers = useMemo(() => {
    const other = fixed.filter((c) => !memoryCodes.has(c) && !reversedCodes.has(c))
    if (net.patterns.length === 0) return [{ name: 'local minimum', ...cellsOf(fixed), colour: tk.tab2 }]
    return [
      { name: 'stored pattern', ...cellsOf(memoryCodes), colour: tk.tab0 },
      { name: 'reversed pattern', ...cellsOf(reversedCodes), colour: tk.tab1 },
      ...(other.length > 0 ? [{ name: 'spurious minimum', ...cellsOf(other), colour: tk.tab2 }] : []),
    ]
  }, [net, fixed, memoryCodes, reversedCodes, tk])

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([{ name: 'path', ...path, colour: tk.tab3, markers: true }]),
          points(markers.map((m) => ({ ...m, size: 8 }))),
          points([{ name: 'now', x: [here[0]], y: [here[1]], colour: tk.fg, size: 11 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'units 1–5 (Gray-code position)', limits: MAP_LIMITS },
          y: { label: 'units 6–10 (Gray-code position)', limits: MAP_LIMITS },
        },
      ),
    [surface, path, markers, here[0], here[1], tk],
  )

  const updates = useMemo(() => Array.from({ length: total + 1 }, (_, i) => i), [total])
  const lastSite = shown > 0 ? traj.sites[shown - 1] : null
  // The energy axes only grow while the network stays the same.
  const xRange = useHeldRange([0, Math.max(1, total)], scenario)
  const yRange = useHeldRange(fitRange(traj.energy), scenario)
  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'energy', x: updates, y: traj.energy, colour: tk.tab3 }]),
          points([{ name: 'now', x: [shown], y: [traj.energy[shown]], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'update', limits: xRange },
          y: { label: 'energy E', limits: yRange },
        },
      ),
    [updates, traj, shown, xRange, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Energy landscape of a ten-unit network"
      playback={pb}
      caption={
        <>
          All 1024 states of ten ±1 units, coloured by energy (light is low). Units 1–5 set the column and units 6–10
          the row, each in Gray-code order, so side-by-side cells differ in one unit and the map wraps around at its
          edges. Markers show the fixed points: states that no single flip can lower. Drag the start state anywhere on
          the map, then play or step through the asynchronous updates one unit at a time; drag along the energy chart to
          go back to any update. At temperature 0 every step keeps or lowers the energy and the path ends in a fixed
          point; above 0 the path can climb out of shallow minima.
        </>
      }
      controls={
        <>
          <Select label="network" value={scenario} options={SCENARIOS} onChange={(v) => set({ network: v })} />
          <NumberField
            label="temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="update-order seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
          <div className="flex w-full flex-wrap items-center gap-2">
            <div className="min-w-0 flex-1">
              <Player controller={pb} stamp={(k) => 'update ' + k} />
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                const [c, r] = cellOf(
                  Math.floor(item(new Generator(keyFromPath(0, seed * 7919 + start)).uniform([])) * (1 << N)),
                )
                set({ col: c, row: r })
              }}
            >
              <Shuffle /> Random start
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'state', value: spinText(spins) },
        { label: 'energy', value: formatNumber(energies[code]) },
        { label: 'last update', value: lastSite === null ? '–' : 'unit ' + (lastSite + 1) },
        { label: 'fixed points', value: String(fixed.length) },
        {
          label: 'now',
          value: isFixedPoint(net.W, spins) ? 'at a fixed point' : traj.converged || temperature > 0 ? 'moving' : '–',
        },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[3fr_2fr]">
        <div
          role="img"
          aria-label="Energy of every state of a ten-unit network, with fixed points and the path of the current run"
          className="min-w-0"
        >
          <ResponsiveChart
            className="min-w-0"
            square
            build={buildMap}
            overlay={
              <DraggablePoints
                points={[[col, row]]}
                constrain={START_CONSTRAINT}
                labels={['start']}
                colour={tk.tab4}
                onChange={([q]) => {
                  if (q) set({ col: Math.round(q[0]), row: Math.round(q[1]) })
                }}
              />
            }
          />
        </div>
        <div role="img" aria-label="Energy after each asynchronous update" className="min-w-0">
          <ResponsiveChart
            className="min-w-0"
            aspect={1.3}
            build={buildEnergy}
            overlay={
              <DraggableLine
                colour={tk.tab4}
                axis="x"
                value={shown}
                onChange={go}
                min={0}
                max={total}
                step={1}
                label="update"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
