import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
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
import { argmax, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { bayesianOptimisationAlgorithm, type BatchStrategy } from 'omai-engine/tune'
import { FORRESTER_BOX, FORRESTER_KERNEL, forresterCurve, forresterObjective } from '../../_shared/forrester'
import { localPenalisation } from '../_shared/localPenalisation'

/** The objective: Forrester, Sóbester and Keane's function on [0, 1], minimum −6.0207 at 0.7572 (from omai). */
const GRID = 201
const Y_RANGE = [-12, 20] as const

type Strategy = 'none' | 'local-penalisation' | BatchStrategy
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'none', label: 'none (EI $q$ times)' },
  { value: 'kriging-believer', label: 'kriging believer (lie $\\mu_t$)' },
  { value: 'constant-liar-min', label: 'constant liar, $L = \\min y$' },
  { value: 'constant-liar-mean', label: 'constant liar, $L = \\text{mean}\\, y$' },
  { value: 'constant-liar-max', label: 'constant liar, $L = \\max y$' },
  { value: 'local-penalisation', label: 'local penalisation' },
  { value: 'thompson', label: 'Thompson sampling, $q$ draws' },
]
const SCORE_LABEL: Record<Strategy, string> = {
  none: 'EI',
  'kriging-believer': 'EI after the lies',
  'constant-liar-min': 'EI after the lies',
  'constant-liar-mean': 'EI after the lies',
  'constant-liar-max': 'EI after the lies',
  'local-penalisation': 'penalised EI',
  thompson: 'negated posterior draw',
}
const isLiar = (s: Strategy) => s.startsWith('constant-liar') || s === 'kriging-believer'

/**
 * One batch of q evaluations (Ginsbourger, Le Riche and Carraro, 2010; González et al., 2016): the Gaussian process is
 * fitted to the real evaluations, then each point of the batch is chosen by the score left after the points before
 * it, which a strategy changes by a pretended value (omai's batch loop), a penaliser or a fresh draw.
 */
export function BatchStrategies() {
  const t = useTokens()
  const { values, set } = useParams({ strategy: 'constant-liar-min' as Strategy, q: 4, init: 5, seed: 4 })
  const { strategy, q, init, seed } = values

  const batch = useMemo(() => {
    const inLoop = strategy !== 'none' && strategy !== 'local-penalisation'
    const alg = bayesianOptimisationAlgorithm(forresterObjective, FORRESTER_BOX, {
      init,
      grid: GRID,
      kernel: FORRESTER_KERNEL,
      acquisition: strategy === 'thompson' ? 'thompson' : 'ei',
      ...(inLoop && q > 1 ? { batch: { size: q, strategy } } : {}),
    })
    const s = Array.from(iterate(alg, { maxSteps: 0, seed }), (x) => x.state)[0]
    const grid = s.grid.map((p) => p[0])
    const mean = [...s.mean]
    const ei = [...s.acquisition]
    let scores: number[][]
    let indices: number[]
    if (strategy === 'local-penalisation') {
      // Penalise the first score around every point already in the batch, then take its maximum.
      scores = []
      indices = []
      for (let j = 0; j < q; j++) {
        const row = localPenalisation(ei, grid, mean, s.sd, indices, s.best)
        scores.push(row)
        indices.push(toFlat(argmax(row))[0])
      }
    } else if (s.batchAcquisition && s.batchIndices) {
      scores = s.batchAcquisition.map((row) => [...row])
      indices = [...s.batchIndices]
    } else {
      // Without a strategy every slot sees the same acquisition, so all q points are its maximiser.
      scores = Array.from({ length: q }, () => ei)
      indices = Array.from({ length: q }, () => s.nextIndex)
    }
    const fantasies = s.fantasies ? [...s.fantasies] : null
    const lie =
      strategy === 'constant-liar-min'
        ? Math.min(...s.y)
        : strategy === 'constant-liar-max'
          ? Math.max(...s.y)
          : strategy === 'constant-liar-mean'
            ? s.y.reduce((a, b) => a + b, 0) / s.y.length
            : NaN
    return {
      grid,
      truth: forresterCurve(grid),
      mean,
      upper: mean.map((m, i) => m + 2 * s.sd[i]),
      lower: mean.map((m, i) => m - 2 * s.sd[i]),
      x: s.x.map((p) => p[0]),
      y: [...s.y],
      best: s.best,
      scores,
      indices,
      // A pending point is drawn at its pretended value, or at the posterior mean when it has none.
      shown: indices.map((k, j) => fantasies?.[j] ?? (Number.isFinite(lie) ? lie : mean[k])),
      pretended: indices.map((_, j) => fantasies?.[j] ?? lie),
    }
  }, [strategy, q, init, seed])

  const key = `${strategy}|${q}|${init}|${seed}`
  const pb = usePlayback(q, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const step = Math.min(pb.frame, q - 1)
  const score = batch.scores[step]
  const index = batch.indices[step]
  const next = batch.grid[index]
  const pending = batch.indices.slice(0, step)
  const draw = strategy === 'thompson' ? score.map((v) => -v) : null
  const label = SCORE_LABEL[strategy]
  const floor = Math.min(0, ...score)
  const aRange = useHeldRange(fitRange([floor, ...score], [0, 1], 0.05), key)

  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$\\mu \\pm 2\\sigma$',
              x: batch.grid,
              lower: batch.lower,
              upper: batch.upper,
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            {
              name: 'objective $f$',
              x: batch.grid,
              y: batch.truth,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'posterior mean $\\mu$', x: batch.grid, y: batch.mean, colour: t.tab0, width: 2 },
            ...(draw ? [{ name: 'posterior draw', x: batch.grid, y: draw, colour: t.tab2, width: 1.5 }] : []),
            {
              name: 'next point of the batch',
              x: [next, next],
              y: [Y_RANGE[0], Y_RANGE[1]],
              colour: t.fg,
              width: 1,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'evaluations', x: batch.x, y: batch.y, colour: t.tab1, size: 8 },
            ...(pending.length > 0 && strategy !== 'none'
              ? [
                  {
                    name: 'pending points',
                    x: pending.map((k) => batch.grid[k]),
                    y: batch.shown.slice(0, step),
                    colour: t.tab2,
                    size: 9,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'posterior and pending points',
          x: { label: 'hyperparameter $\\lambda$', limits: [0, 1] },
          y: { label: '$f(\\lambda)$', limits: Y_RANGE },
        },
      ),
    [batch, draw, next, pending, strategy, step, t],
  )
  const buildScore = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: label,
              x: batch.grid,
              lower: batch.grid.map(() => floor),
              upper: score,
              colour: t.tab3,
              opacity: 0.25,
            },
          ]),
          lines([
            ...(step > 0
              ? [
                  {
                    name: 'score of point 1',
                    x: batch.grid,
                    y: batch.scores[0],
                    colour: t.muted,
                    width: 1,
                    opacity: 0.7,
                  },
                ]
              : []),
            { x: batch.grid, y: score, colour: t.tab3, width: 2 },
          ]),
          points([{ name: 'its maximum', x: [next], y: [score[index]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: label,
          x: { label: 'hyperparameter $\\lambda$', limits: [0, 1] },
          y: { label, limits: aRange },
        },
      ),
    [batch, label, floor, score, step, next, index, aRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Filling a batch: lies, penalties and draws"
      caption="Top: the Forrester objective (grey dashed), the evaluations so far (orange), the Gaussian-process posterior fitted to them with its ±2 sd band (blue), and the points already in the batch (green), drawn at the value a liar pretends they returned or, without a lie, at the posterior mean; the ink dashed vertical line is the next point. Bottom: the score (yellow) that chooses the next point, after the points before it, with the first point's score (grey) for comparison; its maximum (ink) joins the batch. Step through the batch with the player. With no strategy all $q$ points coincide. A constant liar with $L = \min y$ keeps the batch near the incumbent; $L = \max y$ pushes it into unexplored regions. Local penalisation multiplies EI by a factor that is near 0 next to each pending point and leaves the posterior alone. Thompson sampling minimises a fresh posterior draw (green curve) for each point."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select
              label="pending points are handled by"
              value={strategy}
              options={STRATEGIES}
              onChange={(v) => set({ strategy: v })}
            />
            <NumberField
              label="batch size $q$"
              value={q}
              onChange={(v) => set({ q: v })}
              min={1}
              max={8}
              integer
              ladder={[2, 4, 6, 8]}
            />
            <NumberField
              label="evaluations so far"
              value={init}
              onChange={(v) => set({ init: v })}
              min={3}
              max={12}
              integer
              ladder={[4, 5, 8]}
            />
            <NumberField
              label="seed (design)"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={99}
              integer
              ladder={[3, 4, 5, 7]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `point ${f + 1} of ${q}`} />
        </div>
      }
      readouts={[
        { label: 'incumbent', value: formatNumber(batch.best) },
        { label: `point ${step + 1} at $\\lambda$`, value: formatNumber(next) },
        { label: `its ${label}`, value: formatNumber(score[index]) },
        ...(isLiar(strategy)
          ? [
              {
                label: 'pretended value',
                value: Number.isFinite(batch.pretended[step]) ? formatNumber(batch.pretended[step]) : '—',
              },
            ]
          : []),
        {
          label: 'batch so far',
          value: batch.indices
            .slice(0, step + 1)
            .map((k) => formatNumber(batch.grid[k]))
            .join(', '),
        },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 312} narrowAspect={1.5} build={buildPosterior} />
        <ResponsiveChart aspect={720 / 208} narrowAspect={2.2} build={buildScore} />
      </div>
    </FigureFrame>
  )
}
