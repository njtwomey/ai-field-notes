import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { FEATURES, OUTPUTS, type RankInput, type RankResult, SIZES } from './rank.stage'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '…')
const RANKS = Array.from({ length: OUTPUTS }, (_, r) => r + 1)

/**
 * Held-out error of reduced-rank regression at every rank against separate least-squares fits, for six outputs driven
 * by a low-rank coefficient matrix: error against rank at one training size, and error against training size at one
 * rank.
 */
export function RankSweep() {
  const t = useTokens()
  const { values, set } = useParams({ rank: 2, n: 30, trueRank: 2, noise: 1, seed: 1 })
  const { rank, n, trueRank, noise, seed } = values
  const input = useMemo((): RankInput => ({ trueRank, noise, seed }), [trueRank, noise, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, RankResult>({
        name: 'fitting every rank at every training size',
        module: 'multioutput-regression/rank',
        fn: 'rankStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<RankResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<RankResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const stale = job.phase === 'running'

  const s = SIZES.reduce(
    (best, v, k) => (Math.abs(Math.log(v / n)) < Math.abs(Math.log(SIZES[best] / n)) ? k : best),
    0,
  )
  const r = Math.max(1, Math.min(OUTPUTS, Math.round(rank)))
  const floor = noise * noise

  const buildRank = useCallback(
    (fig: Figure) => {
      const ys = run ? run.reduced[s] : []
      const curves: Curve[] = [
        {
          name: 'reduced-rank regression',
          x: run ? RANKS : [],
          y: ys,
          colour: t.tab1,
          width: 2,
          markers: true,
          opacity: stale ? 0.4 : 1,
        },
        {
          name: 'separate least-squares fits',
          x: run ? [1, OUTPUTS] : [],
          y: run ? [run.separate[s], run.separate[s]] : [],
          colour: t.tab0,
          dash: 'dashed',
        },
        { name: 'noise floor $\\sigma^2$', x: [1, OUTPUTS], y: [floor, floor], colour: t.muted, dash: 'dotted' },
      ]
      const best = ys.length > 0 ? ys.reduce((bi, v, i) => (v < ys[bi] ? i : bi), 0) : -1
      return cartesian(
        [
          lines(curves),
          ...(best >= 0
            ? [
                points([
                  {
                    name: 'best rank',
                    x: [best + 1],
                    y: [ys[best]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: `${SIZES[s]} training rows`,
          x: { label: 'rank of the coefficient matrix', limits: [1, OUTPUTS] },
          y: { label: 'held-out mean squared error' },
        },
      )
    },
    [run, s, floor, stale, t],
  )

  const buildSize = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        {
          name: 'separate least-squares fits (= regressor chain)',
          x: run ? SIZES : [],
          y: run ? run.separate : [],
          colour: t.tab0,
          width: 2,
          opacity: stale ? 0.4 : 1,
        },
        {
          name: `reduced-rank regression, rank ${r}`,
          x: run ? SIZES : [],
          y: run ? run.reduced.map((row) => row[r - 1]) : [],
          colour: t.tab1,
          width: 2,
          opacity: stale ? 0.4 : 1,
        },
        {
          name: 'noise floor $\\sigma^2$',
          x: [SIZES[0], SIZES[SIZES.length - 1]],
          y: [floor, floor],
          colour: t.muted,
          dash: 'dotted',
        },
      ]
      return cartesian(
        [
          lines(curves),
          ...(run
            ? [
                points([
                  {
                    name: 'chosen training size',
                    x: [SIZES[s]],
                    y: [run.reduced[s][r - 1]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: `rank ${r}`,
          x: { label: 'training rows (log scale)', scale: 'log', limits: [SIZES[0], SIZES[SIZES.length - 1]] },
          y: { label: 'held-out mean squared error' },
        },
      )
    },
    [run, r, s, floor, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reduced-rank regression against separate fits"
      caption={`Six outputs from ten standard-normal features, $\\mathbf{Y} = \\mathbf{X} \\mathbf{B} + \\mathbf{E}$, where the 10 × 6 coefficient matrix $\\mathbf{B}$ has rank ${trueRank} and the noise $\\mathbf{E}$ has standard deviation ${formatNumber(noise)}; each output's signal has variance about 1. Every fit is least squares with an intercept, scored on 2000 held-out rows. Left: held-out error against the rank imposed on the coefficient matrix at one training size; rank 6 is ordinary least squares, which equals the separate fits (dashed); the dotted line is the noise floor $\\sigma^2$. Right: held-out error against the number of training rows for the separate fits and for reduced-rank regression at the chosen rank. Drag the vertical line on the left, or type a value, to choose the rank. With few rows the low-rank fits are far better, because a rank-2 coefficient matrix has 2 × (10 + 6 − 2) = 28 free numbers instead of 60; with many rows every rank at or above the true one approaches the noise floor, and a rank below it stays biased. A regressor chain of least-squares fits gives the same predictions as the separate fits (largest gap ${run ? run.chainGap.toExponential(1) : '…'}).${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="imposed rank"
            value={rank}
            onChange={(v) => set({ rank: v })}
            min={1}
            max={OUTPUTS}
            integer
            ladder={[1, 2, OUTPUTS]}
          />
          <NumberField
            label="training rows (left)"
            value={n}
            onChange={(v) => set({ n: v })}
            min={SIZES[0]}
            max={SIZES[SIZES.length - 1]}
            integer
            ladder={[20, 50, 200, 800]}
          />
          <NumberField
            label="true rank of B"
            value={trueRank}
            onChange={(v) => set({ trueRank: v })}
            min={1}
            max={OUTPUTS}
            integer
            ladder={[1, 2, 4]}
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={2}
            step={0.1}
            ladder={[0.5, 1, 2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: `reduced-rank, rank ${r}, ${SIZES[s]} rows`, value: fmt(run?.reduced[s][r - 1]) },
        { label: `separate fits, ${SIZES[s]} rows`, value: fmt(run?.separate[s]) },
        { label: 'regressor chain', value: fmt(run?.chain[s]) },
        {
          label: 'coefficients estimated (rank r / separate)',
          value: `${r * (FEATURES + OUTPUTS - r)} / ${FEATURES * OUTPUTS}`,
        },
      ]}
    >
      <div className="grid w-full gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.25}
          build={buildRank}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={r}
              onChange={(x) => set({ rank: Math.max(1, Math.min(OUTPUTS, Math.round(x))) })}
              min={1}
              max={OUTPUTS}
              step={1}
              label="imposed rank"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildSize} />
      </div>
    </FigureFrame>
  )
}
