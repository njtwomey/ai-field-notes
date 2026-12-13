import { useCallback, useEffect } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure-helpers'
import { A_GRID, PLANETS, type SymbolicInput, type SymbolicRun } from './symbolic.stage'

/** Errors below this are drawn on the floor of the log axis. */
const FLOOR = 1e-4
const clip = (v: number) => (Number.isFinite(v) ? Math.max(FLOOR, v) : Number.NaN)

/**
 * Genetic programming on Kepler's data: each generation's trees by size and error, the Pareto front of the best error
 * at each size so far, and the best tree's curve through the planets.
 */
export function SymbolicSearch() {
  const t = useTokens()
  const { values, set } = useParams({
    generations: 40,
    population: 200,
    parsimony: 0.01,
    withSqrt: true as boolean,
    seed: 2,
  })
  const { generations, population, parsimony, withSqrt, seed } = values

  const job = useJob<SymbolicRun>({
    inputs: [generations, population, parsimony, withSqrt, seed],
    stages: [
      contentStage<undefined, SymbolicRun>({
        name: 'evolving formulas',
        module: 'symbolic-regression/symbolic',
        fn: 'searchFormulas',
        input: (): SymbolicInput => ({ generations, population, parsimony, withSqrt, seed }),
      }),
    ],
  })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const count = Math.max(1, run?.generations.length ?? 1)
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const g = run?.generations[Math.min(playback.frame, count - 1)]

  const buildFront = useCallback(
    (fig: Figure) =>
      cartesian(
        g
          ? [
              points([
                { name: 'population', x: g.sizes, y: g.errors.map(clip), colour: t.muted, size: 4, opacity: 0.5 },
              ]),
              lines([
                {
                  name: 'Pareto front so far',
                  x: g.front.map((m) => m.size),
                  y: g.front.map((m) => clip(m.mse)),
                  colour: t.fg,
                  step: 'end',
                },
              ]),
              points([
                {
                  x: g.front.map((m) => m.size),
                  y: g.front.map((m) => clip(m.mse)),
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 9,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'complexity against error',
          x: { label: 'tree size (nodes)', limits: [0, 30] },
          y: { label: 'mean squared error (years$^2$)', scale: 'log', limits: [FLOOR, 1e5] },
        },
      ),
    [g, t],
  )

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$T = a^{3/2}$', x: A_GRID, y: A_GRID.map((a) => a ** 1.5), colour: t.fg, dash: 'dashed' },
            ...(g
              ? [{ name: 'best tree', x: A_GRID, y: g.best.curve.map((v) => (v > 0 ? v : Number.NaN)), colour: t.tab0 }]
              : []),
          ]),
          points([
            {
              name: 'planets',
              x: PLANETS.map((p) => p.a),
              y: PLANETS.map((p) => p.period),
              labels: PLANETS.map((p) => p.name),
              labelSize: 10,
              colour: t.fg,
              size: 7,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'orbital period against distance',
          x: { label: 'semi-major axis $a$ (AU)', scale: 'log', limits: [0.3, 40] },
          y: { label: 'period $T$ (years)', scale: 'log', limits: [0.1, 300] },
        },
      ),
    [g, t],
  )

  const front = g ? g.front.map((m) => `${m.formula} (size ${m.size}, ${formatNumber(m.mse)})`).join(';  ') : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rediscovering Kepler's third law by genetic programming"
      caption={`The data are the semi-major axis $a$ (astronomical units) and orbital period $T$ (years) of the eight planets. Genetic programming evolves a population of expression trees built from $a$, the constants 1 and 2, the operations $+$, $-$, $\\times$, protected $\\div$ and, when included, $\\sqrt{|\\cdot|}$. Each generation keeps trees by tournament on fitness $= -$(mean squared error) $-$ parsimony $\\times$ size and breeds them by subtree crossover and mutation. Left: every tree of the shown generation (grey) and the Pareto front of the smallest error at each size seen so far (diamonds). Right: the planets on log axes, Kepler's law $T = a^{3/2}$ (dashed) and the tree with the best fitness in the generation. Scrub the generations with the player. Without the square root, no small tree fits.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="generations"
              value={generations}
              onChange={(v) => set({ generations: v })}
              min={1}
              max={300}
              step={1}
              integer
              ladder={[20, 40, 100]}
            />
            <NumberField
              label="population"
              value={population}
              onChange={(v) => set({ population: v })}
              min={20}
              max={1000}
              step={10}
              integer
              ladder={[100, 200, 500]}
            />
            <NumberField
              label="parsimony per node"
              value={parsimony}
              onChange={(v) => set({ parsimony: v })}
              min={0}
              max={10}
              ladder={[0, 0.01, 0.1, 1]}
            />
            <Toggle label="include $\sqrt{\cdot}$" value={withSqrt} onChange={(v) => set({ withSqrt: v })} />
            <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          </div>
          <Player controller={playback} stamp={(frame) => `generation ${frame}`} />
        </div>
      }
      readouts={[
        {
          label: 'status',
          value: job.phase === 'running' ? `evolving… ${Math.round(100 * job.progress)}%` : job.phase,
        },
        {
          label: 'best tree',
          value: g ? `${g.best.formula} (size ${g.best.size}, MSE ${formatNumber(g.best.mse)})` : '…',
        },
        { label: 'Pareto front', value: front },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.15} build={buildFront} />
        <ResponsiveChart aspect={1.15} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
