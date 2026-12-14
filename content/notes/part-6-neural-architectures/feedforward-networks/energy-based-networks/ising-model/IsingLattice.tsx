import { RotateCcw, StepForward } from 'lucide-react'
import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'
import { PixelImage } from '../_shared/PixelImage'
import { PlayButton } from '../_shared/Playback'
import { usePlayLoop } from '../_shared/usePlayLoop'
import {
  T_CRITICAL,
  latticeEnergy,
  magnetisation,
  onsagerMagnetisation,
  pixelBox,
  randomLattice,
  sweepLattice,
  uniformLattice,
  updateSpin,
  type Lattice,
  type Rule,
  type SpinUpdate,
} from '../_shared/spins'

const L = 64
const HISTORY = 1500
/** Sweeps averaged for the point on the phase diagram. */
const WINDOW = 100
const SPEEDS = [1, 4, 15, 60]

type Scenario = 'hot' | 'ordered' | 'quench' | 'critical' | 'field'
const SCENARIOS: { value: Scenario; label: string; T: number; h: number; start: 'random' | 'up' }[] = [
  { value: 'hot', label: 'hot, random start', T: 3.5, h: 0, start: 'random' },
  { value: 'ordered', label: 'all up, T = 1.8', T: 1.8, h: 0, start: 'up' },
  { value: 'quench', label: 'quench to T = 1', T: 1, h: 0, start: 'random' },
  { value: 'critical', label: 'near critical T', T: 2.27, h: 0, start: 'random' },
  { value: 'field', label: 'field against the order', T: 1.6, h: -0.25, start: 'up' },
]

const RULES: { value: Rule; label: string }[] = [
  { value: 'metropolis', label: 'Metropolis' },
  { value: 'glauber', label: 'Glauber (heat bath)' },
]

/** The mutable simulation: the lattice and its trace. Re-rendering is driven by `tick`. */
type Sim = {
  id: number
  lattice: Lattice
  uniform: () => number
  sweeps: number
  /** Single-spin updates since the last whole sweep. */
  partial: number
  history: { sweep: number[]; m: number[]; e: number[] }
  last: SpinUpdate | null
}

function createSim(id: number, scenario: Scenario, seed: number): Sim {
  const spec = SCENARIOS.find((s) => s.value === scenario) ?? SCENARIOS[3]
  const g = new Generator(keyFromPath(0, seed))
  const uniform = () => item(g.uniform([]))
  const lattice = spec.start === 'up' ? uniformLattice(L, 1) : randomLattice(L, uniform)
  return {
    id,
    lattice,
    uniform,
    sweeps: 0,
    partial: 0,
    history: { sweep: [0], m: [magnetisation(lattice)], e: [latticeEnergy(lattice, spec.h)] },
    last: null,
  }
}

function record(sim: Sim, h: number) {
  const { history } = sim
  history.sweep.push(sim.sweeps)
  history.m.push(magnetisation(sim.lattice))
  history.e.push(latticeEnergy(sim.lattice, h))
  if (history.sweep.length > HISTORY) {
    history.sweep.shift()
    history.m.shift()
    history.e.shift()
  }
}

/** Run n whole sweeps and record the trace after each. Mutates the simulation. */
function advanceSweeps(sim: Sim, n: number, T: number, h: number, rule: Rule) {
  for (let k = 0; k < n; k++) {
    sweepLattice(sim.lattice, T, h, rule, sim.uniform)
    sim.sweeps += 1
    record(sim, h)
  }
  sim.partial = 0
  sim.last = null
}

/** One single-spin update, remembered for the readout; a completed sweep is recorded. Mutates the simulation. */
function advanceSpin(sim: Sim, T: number, h: number, rule: Rule) {
  sim.last = updateSpin(sim.lattice, T, h, rule, sim.uniform)
  sim.partial += 1
  if (sim.partial >= L * L) {
    sim.partial = 0
    sim.sweeps += 1
    record(sim, h)
  }
}

/** Flip the 5 × 5 block centred on (c0, r0) to the opposite of its centre spin. Mutates the lattice. */
function flipBlock(sim: Sim, c0: number, r0: number) {
  const { s } = sim.lattice
  const sign = -s[r0 * L + c0] as 1 | -1
  for (let dr = -2; dr <= 2; dr++)
    for (let dc = -2; dc <= 2; dc++) s[((r0 + dr + L) % L) * L + ((c0 + dc + L) % L)] = sign
}

const CURVE_T = toFlat(linspace(0.5, 5, 181))
const CURVE_M = CURVE_T.map(onsagerMagnetisation)

/**
 * A 64 × 64 Ising lattice with periodic edges, simulated with Metropolis or Glauber single-spin updates. Scenarios set
 * the temperature, field and starting state; the sliders then change the temperature and field of the running system.
 */
export function IsingLattice() {
  const tk = useTokens()
  const { values: p, set } = useParams({
    scenario: 'critical' as Scenario,
    T: 2.27,
    h: 0,
    rule: 'metropolis' as Rule,
    speed: 2,
    seed: 1,
  })
  const { scenario, T, h, rule, speed, seed } = p
  const [playing, setPlaying] = useState(false)
  const [generation, setGeneration] = useState(0)
  const [, setTick] = useState(0)

  const sim = useMemo(() => createSim(generation, scenario, seed), [generation, scenario, seed])
  const refresh = () => setTick((k) => k + 1)

  const runSweeps = (n: number) => {
    advanceSweeps(sim, n, T, h, rule)
    refresh()
  }

  const stepSpin = () => {
    setPlaying(false)
    advanceSpin(sim, T, h, rule)
    refresh()
  }

  usePlayLoop(playing, SPEEDS[speed] ?? 15, (n) => {
    runSweeps(n)
    return true
  })

  // Clicking flips a 5 × 5 block, e.g. to seed a droplet of the opposite phase.
  const onCell = (c0: number, r0: number) => {
    flipBlock(sim, c0, r0)
    refresh()
  }

  const values = Float32Array.from(sim.lattice.s)
  const last = sim.last
  const site = last ? last.site : -1
  const paths = useMemo(
    () => (site < 0 ? [] : [{ ...pixelBox(site % L, Math.floor(site / L)), colour: tk.fg }]),
    [site, tk.fg],
  )

  const { history } = sim
  const m = history.m[history.m.length - 1]
  const e = history.e[history.e.length - 1]
  const recent = history.m.slice(-WINDOW)
  const meanAbsM = recent.reduce((a, v) => a + Math.abs(v), 0) / recent.length
  const first = history.sweep[0]
  const lastSweep = history.sweep[history.sweep.length - 1]

  const buildTraces = (fig: Figure) =>
    cartesian(
      [
        lines([
          { name: 'magnetisation $m$', x: [...history.sweep], y: [...history.m], colour: tk.tab0 },
          { name: 'energy per spin', x: [...history.sweep], y: [...history.e], colour: tk.tab1 },
        ]),
      ],
      {
        figure: fig,
        x: { label: 'sweep', limits: [first, Math.max(lastSweep, first + 10)] },
        y: { label: 'per spin', limits: [-2.2, 1.1] },
      },
    )

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Onsager–Yang $|m|$, infinite lattice', x: CURVE_T, y: CURVE_M, colour: tk.tab2 }]),
          points([{ name: `simulated $|m|$, last ${WINDOW} sweeps`, x: [T], y: [meanAbsM], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'temperature $T$', limits: [0.5, 5] },
          y: { label: '$|m|$', limits: [0, 1.05] },
        },
      ),
    [T, meanAbsM, tk],
  )

  const chooseScenario = (v: Scenario) => {
    const spec = SCENARIOS.find((s) => s.value === v) ?? SCENARIOS[3]
    setPlaying(false)
    set({ scenario: v, T: spec.T, h: spec.h })
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ising lattice explorer"
      caption={
        <>
          A 64 × 64 lattice of spins (red +1, blue −1) with periodic edges and coupling J = 1. Each sweep makes 4096
          single-spin updates at random sites. Pick a scenario, press Play, and change the temperature T while it runs.
          Below the critical temperature 2.269 domains grow and the magnetisation settles near ±m(T); above it the spins
          stay mixed; near it domains of every size appear. Step one spin to see the flip cost ΔE and the flip
          probability. Click the lattice to flip a 5 × 5 block, and drag the temperature line on the phase diagram.
        </>
      }
      controls={
        <>
          <Select label="scenario" value={scenario} options={SCENARIOS} onChange={chooseScenario} />
          <NumberField
            label="temperature $T$"
            value={T}
            onChange={(v) => set({ T: v })}
            min={0.5}
            max={5}
            step={0.01}
          />
          <NumberField label="field $h$" value={h} onChange={(v) => set({ h: v })} min={-1} max={1} step={0.01} />
          <Select label="update rule" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          <NumberField
            label="sweeps per second"
            value={speed}
            onChange={(v) => set({ speed: v })}
            min={0}
            max={SPEEDS.length - 1}
            step={1}
            integer
            format={(v) => String(SPEEDS[v] ?? v)}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
          <div className="flex flex-wrap gap-2 self-end">
            <PlayButton playing={playing} onToggle={() => setPlaying((q) => !q)} />
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setPlaying(false)
                runSweeps(1)
              }}
            >
              <StepForward /> Sweep
            </Button>
            <Button variant="outline" size="sm" onClick={stepSpin}>
              <StepForward /> One spin
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setGeneration((k) => k + 1)
                setPlaying(false)
              }}
            >
              <RotateCcw /> Restart
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'sweep', value: `${sim.sweeps}${sim.partial ? ` + ${sim.partial} spins` : ''}` },
        { label: 'm', value: formatNumber(m) },
        { label: 'energy per spin', value: formatNumber(e) },
        { label: 'T / critical T', value: formatNumber(T / T_CRITICAL) },
        ...(last
          ? [
              {
                label: 'last spin',
                value: `ΔE = ${formatNumber(last.dE)}, p(flip) = ${formatNumber(last.p)}, ${last.flipped ? 'flipped' : 'kept'}`,
              },
            ]
          : []),
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[1fr_1fr]">
        <PixelImage
          width={L}
          height={L}
          values={values}
          paths={paths}
          onCell={onCell}
          ariaLabel="Spins of the Ising lattice"
          className="mx-auto w-full max-w-[420px]"
        />
        <div className="flex min-w-0 flex-col gap-2">
          <div role="img" aria-label="Magnetisation and energy per spin over sweeps">
            <ResponsiveChart className="min-w-0" aspect={2.2} build={buildTraces} />
          </div>
          <div role="img" aria-label="Spontaneous magnetisation against temperature, with the simulated value">
            <ResponsiveChart
              className="min-w-0"
              aspect={2.2}
              build={buildPhase}
              overlay={
                <DraggableLine
                  colour={tk.tab3}
                  axis="x"
                  value={T}
                  onChange={(v) => set({ T: Math.round(Math.min(5, Math.max(0.5, v)) * 100) / 100 })}
                  min={0.5}
                  max={5}
                  label="T"
                />
              }
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
