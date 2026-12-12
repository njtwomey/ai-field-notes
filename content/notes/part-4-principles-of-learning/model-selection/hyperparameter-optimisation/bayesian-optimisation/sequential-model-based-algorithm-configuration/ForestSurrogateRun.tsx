import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { forresterLow } from '../../_shared/forrester'
import { smacAlgorithm, surrogateMoments, type Surrogate } from '../_shared/forestLoop'

/**
 * A positive cost: the Forrester function plus 7, the low-fidelity form a f(λ) + b(λ − 0.5) − c with a = 1, b = 0 and
 * c = −7. Its minimum is 0.979 at λ = 0.757, with a shallow local minimum of 6.01 near 0.14.
 */
const COST = forresterLow({ a: 1, b: 0, c: -7 })
const GRID = toFlat(linspace(0, 1, 201))
const COST_CURVE = COST.curve(GRID)
const INIT = 3
const SURROGATES: { value: Surrogate; label: string }[] = [
  { value: 'random-forest', label: 'random forest (SMAC)' },
  { value: 'gp', label: 'Gaussian process' },
]

/** Rows of a B × m matrix as one polyline, the rows separated by NaN, for a single thin layer. */
function polyline(grid: readonly number[], rows: readonly (readonly number[])[]) {
  return { x: rows.flatMap(() => [...grid, NaN]), y: rows.flatMap((row) => [...row, NaN]) }
}

/**
 * SMAC's loop on one dimension: a random forest (or a Gaussian process) fitted to the evaluations, its trees'
 * predictions, mean and spread, expected improvement (log-normal with a log cost), and a random point every k-th choice.
 */
export function ForestSurrogateRun() {
  const t = useTokens()
  const { values, set } = useParams({
    surrogate: 'random-forest' as Surrogate,
    trees: 10,
    every: 2,
    logCost: false as boolean,
    gp: false as boolean,
    budget: 20,
    seed: 1,
  })
  const { surrogate, trees, every, logCost, budget, seed } = values
  const showGp = values.gp && surrogate === 'random-forest'

  const states = useMemo(
    () =>
      Array.from(
        iterate(
          smacAlgorithm(COST.at, { init: INIT, grid: GRID, surrogate, trees, interleaveRandom: every, logCost }),
          {
            maxSteps: budget,
            key: keyFromPath(0, 'smac', seed),
          },
        ),
        (s) => s.state,
      ),
    [surrogate, trees, every, logCost, budget, seed],
  )

  const key = `${surrogate}|${trees}|${every}|${logCost}|${budget}|${seed}`
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const at = Math.min(pb.frame, states.length - 1)
  const s = states[at]
  // With a log cost the surrogate, its trees and its band are on the scale of ln f, so the data are drawn there too.
  const scale = useCallback((v: number) => (logCost ? Math.log(v) : v), [logCost])

  const v = useMemo(() => {
    // Which evaluations were random: the choice made in state i is evaluation INIT + i + 1.
    const random = s.x.map((_, i) => i >= INIT && states[i - INIT].random)
    return {
      upper: s.mean.map((m, i) => m + 2 * s.sd[i]),
      lower: s.mean.map((m, i) => m - 2 * s.sd[i]),
      trees: s.treePredictions ? polyline(GRID, s.treePredictions) : null,
      random,
    }
  }, [s, states])

  // The Gaussian process fitted to exactly the evaluations the forest has seen, for comparison.
  const gp = useMemo(() => {
    if (!showGp) return null
    const z = logCost ? s.y.map(Math.log) : s.y
    const m = surrogateMoments(s.x, z, GRID, { surrogate: 'gp', trees: 0, key: keyFromPath(0, 'smac-gp', seed) })
    return { mean: m.mean, upper: m.mean.map((x, i) => x + 2 * m.sd[i]), lower: m.mean.map((x, i) => x - 2 * m.sd[i]) }
  }, [showGp, logCost, s, seed])

  const progress = useMemo(() => {
    const ys = states[states.length - 1].y.slice(0, INIT + at)
    let best = Infinity
    return { n: ys.map((_, i) => i + 1), best: ys.map((y) => (best = Math.min(best, y))) }
  }, [states, at])

  const chosen = s.x.map((_, i) => i).filter((i) => !v.random[i])
  const random = s.x.map((_, i) => i).filter((i) => v.random[i])
  const truth = useMemo(() => COST_CURVE.map(scale), [scale])
  const yRange: [number, number] = logCost ? [-0.5, 3.5] : [-2, 25]
  const evalsRandom = random.filter((i) => i < progress.n.length)
  const aRange = useHeldRange(fitRange([0, ...s.acquisition], [0, 1], 0.05), key)
  const lam = { label: 'hyperparameter λ', limits: [0, 1] as const }

  const buildSurrogate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            { name: 'mean ± 2 sd', x: GRID, lower: v.lower, upper: v.upper, colour: t.tab0, opacity: 0.15 },
            ...(gp
              ? [{ name: 'GP ± 2 sd', x: GRID, lower: gp.lower, upper: gp.upper, colour: t.tab6, opacity: 0.12 }]
              : []),
          ]),
          lines([
            ...(v.trees ? [{ ...v.trees, colour: t.tab0, width: 1, opacity: 0.45 }] : []),
            { name: 'cost f', x: GRID, y: truth, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'surrogate mean', x: GRID, y: s.mean, colour: t.tab0, width: 2 },
            ...(gp
              ? [{ name: 'GP mean', x: GRID, y: gp.mean, colour: t.tab6, width: 2, dash: 'dashed' as const }]
              : []),
            { name: 'next λ', x: [s.next, s.next], y: yRange, colour: t.fg, width: 1, dash: 'dashed' },
          ]),
          points([
            ...(chosen.length > 0
              ? [
                  {
                    name: 'evaluations',
                    x: chosen.map((i) => s.x[i]),
                    y: chosen.map((i) => scale(s.y[i])),
                    colour: t.tab1,
                    size: 8,
                  },
                ]
              : []),
            ...(random.length > 0
              ? [
                  {
                    name: 'random evaluations',
                    x: random.map((i) => s.x[i]),
                    y: random.map((i) => scale(s.y[i])),
                    colour: t.tab2,
                    size: 8,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: surrogate === 'gp' ? 'Gaussian-process surrogate' : 'forest surrogate',
          x: lam,
          y: { label: logCost ? 'ln f(λ)' : 'cost f(λ)', limits: yRange },
        },
      ),
    [v, gp, truth, s, yRange, chosen, random, scale, surrogate, logCost, t],
  )
  const buildAcquisition = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: logCost ? 'log-normal EI' : 'EI',
              x: GRID,
              lower: GRID.map(() => 0),
              upper: s.acquisition,
              colour: t.tab3,
              opacity: 0.25,
            },
          ]),
          lines([{ x: GRID, y: s.acquisition, colour: t.tab3, width: 2 }]),
          ...(s.random
            ? []
            : [points([{ name: 'its maximum', x: [s.next], y: [s.acquisition[s.nextIndex]], colour: t.fg, size: 9 }])]),
        ],
        {
          figure: fig,
          title: s.random ? 'acquisition (next choice is random)' : 'acquisition',
          x: lam,
          y: { label: logCost ? 'log-normal EI' : 'EI', limits: aRange },
        },
      ),
    [s, aRange, logCost, t],
  )
  const buildProgress = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true minimum',
              x: [1, INIT + budget],
              y: [COST.minimum, COST.minimum],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'best cost so far', x: progress.n, y: progress.best, colour: t.tab1, width: 2, markers: true },
          ]),
          ...(evalsRandom.length > 0
            ? [
                points([
                  {
                    name: 'after a random evaluation',
                    x: evalsRandom.map((i) => i + 1),
                    y: evalsRandom.map((i) => progress.best[i]),
                    colour: t.tab2,
                    size: 8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'progress',
          x: {
            label: 'evaluations',
            limits: [1, INIT + budget],
            format: (x) => (Number.isInteger(x) ? String(x) : ''),
          },
          y: { label: 'best cost so far', limits: [0, 12] },
        },
      ),
    [budget, progress, evalsRandom, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="A random-forest surrogate, one evaluation at a time"
      caption="Top: a positive cost, the Forrester function plus 7 (dashed), the evaluations so far (orange, or green when chosen at random), the surrogate's mean with its ±2 sd band, and for the forest each tree's prediction (thin lines). Middle: expected improvement over the 201 candidates; its maximum is the next evaluation unless the choice is a random one. Bottom: the best cost observed, with random evaluations marked. Step through with the player. The forest's mean is a step function and its spread is the disagreement of trees grown on different bootstrap samples: largest where few evaluations constrain the splits, and flat beyond the outermost evaluation. Switch on the Gaussian process on the same evaluations to compare its smooth mean and its band, which widens with distance from the data. Set the random interleaving to 0 to let EI choose every point, and model ln f to score candidates by the log-normal expected improvement in the cost itself."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="surrogate" value={surrogate} options={SURROGATES} onChange={(x) => set({ surrogate: x })} />
            {surrogate === 'random-forest' && (
              <NumberField
                label="trees B"
                value={trees}
                onChange={(x) => set({ trees: x })}
                min={1}
                max={200}
                integer
                slider={false}
                ladder={[3, 10, 30, 100]}
              />
            )}
            <NumberField
              label="random point every k-th choice (0: never)"
              value={every}
              onChange={(x) => set({ every: x })}
              min={0}
              max={10}
              integer
              slider={false}
              ladder={[0, 2, 3, 5]}
            />
            <Toggle label="model ln f (log-normal EI)" value={logCost} onChange={(x) => set({ logCost: x })} />
            {surrogate === 'random-forest' && (
              <Toggle label="GP posterior on the same evaluations" value={values.gp} onChange={(x) => set({ gp: x })} />
            )}
            <NumberField
              label="evaluations after the design"
              value={budget}
              onChange={(x) => set({ budget: x })}
              min={1}
              max={40}
              integer
              slider={false}
              ladder={[10, 20, 40]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={99}
              integer
              slider={false}
              ladder={[0, 1, 2, 3]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `${INIT + f} evaluations`} />
        </div>
      }
      readouts={[
        { label: 'evaluations', value: String(s.evaluations) },
        { label: 'incumbent cost', value: formatNumber(s.best) },
        { label: 'at λ', value: formatNumber(s.bestX) },
        { label: 'next λ', value: `${formatNumber(s.next)}${s.random ? ' (random)' : ''}` },
        { label: 'EI at next λ', value: formatNumber(s.acquisition[s.nextIndex]) },
        { label: 'true minimum', value: `${formatNumber(COST.minimum)} at 0.757` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 283} narrowAspect={1.6} build={buildSurrogate} />
        <ResponsiveChart aspect={720 / 189} narrowAspect={2.4} build={buildAcquisition} />
        <ResponsiveChart aspect={720 / 189} narrowAspect={2.4} build={buildProgress} />
      </div>
    </FigureFrame>
  )
}
