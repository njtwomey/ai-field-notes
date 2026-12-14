import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, segments, type Segment } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { edgeRecovery } from 'omai-engine/covariance'
import { glassoAt, glassoStudy, pairs, ringPrecision } from '../_shared/graphs'

const P = 10
/** The true graph: a ring of ten variables (partial correlation 0.35) and two chords, 0–5 and 2–7 (0.25). */
const TRUTH = ringPrecision(
  P,
  0.35,
  [
    [0, 5],
    [2, 7],
  ],
  0.25,
)
const PAIRS = pairs(P)
const IS_EDGE = PAIRS.map(([i, j]) => TRUTH.graph[i][j])
const NODE = Array.from({ length: P }, (_, k) => {
  const a = Math.PI / 2 - (2 * Math.PI * k) / P
  return [Math.cos(a), Math.sin(a)] as const
})

/** Many curves of one kind as one NaN-broken curve, so a legend shows the kind once. */
const joined = (xs: readonly number[], ys: readonly (readonly number[])[]) => ({
  x: ys.flatMap(() => [...xs, Number.NaN]),
  y: ys.flatMap((y) => [...y, Number.NaN]),
})

/**
 * The regularisation path of the graphical lasso on a sample from a sparse Gaussian graphical model: the partial
 * correlation of every pair as the penalty λ falls, and the estimated graph at one λ against the true one.
 */
export function GlassoPath() {
  const t = useTokens()
  const { values, set } = useParams({ n: 200, lambda: 0.25, gamma: 0.5, seed: 1 })
  const { n, lambda, gamma, seed } = values

  const study = useMemo(() => glassoStudy(TRUTH.covariance, n, seed, gamma), [n, seed, gamma])
  const top = study.alphas[0]
  const lam = Math.min(Math.max(lambda, study.alphas[study.alphas.length - 1]), top)
  const fit = useMemo(() => glassoAt(study.s, lam), [study, lam])
  const recovery = edgeRecovery(fit.graph, TRUTH.graph)

  const buildPath = useCallback(
    (fig: Figure) => {
      const truePaths = study.paths.filter((_, k) => IS_EDGE[k])
      const falsePaths = study.paths.filter((_, k) => !IS_EDGE[k])
      return cartesian(
        [
          lines([
            { name: 'pairs with no true edge', ...joined(study.alphas, falsePaths), colour: t.tab7, width: 1.2 },
            { name: 'true edges', ...joined(study.alphas, truePaths), colour: t.tab0, width: 1.8 },
            {
              name: 'extended BIC choice',
              x: [study.chosen, study.chosen],
              y: [-0.1, 0.6],
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'penalty $\\lambda$', scale: 'log', limits: [study.alphas[study.alphas.length - 1], top] },
          y: { label: 'partial correlation', limits: [-0.1, 0.6] },
        },
      )
    },
    [study, t],
  )

  const buildGraph = useCallback(
    (fig: Figure) => {
      const found: Segment[] = []
      const wrong: Segment[] = []
      const missed: Segment[] = []
      PAIRS.forEach(([i, j]) => {
        const s = { from: NODE[i], to: NODE[j] }
        if (fit.graph[i][j]) (TRUTH.graph[i][j] ? found : wrong).push(s)
        else if (TRUTH.graph[i][j]) missed.push(s)
      })
      return cartesian(
        [
          ...(missed.length > 0
            ? [segments(missed, { name: 'missed true edge', colour: t.muted, width: 1.5, dash: 'dashed' })]
            : []),
          ...(wrong.length > 0 ? [segments(wrong, { name: 'false edge', colour: t.tab7, width: 2 })] : []),
          ...(found.length > 0 ? [segments(found, { name: 'true edge found', colour: t.tab0, width: 2.5 })] : []),
          points([
            { name: 'variable', x: NODE.map((v) => v[0]), y: NODE.map((v) => v[1]), colour: t.fg, size: 12 },
            {
              name: 'index',
              x: NODE.map((v) => 1.2 * v[0]),
              y: NODE.map((v) => 1.2 * v[1]),
              symbol: 'none',
              labels: NODE.map((_, k) => String(k)),
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { show: false, splitLine: false, limits: [-1.4, 1.4] },
          y: { show: false, splitLine: false, limits: [-1.4, 1.4] },
        },
      )
    },
    [fit, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The graphical lasso path and the graph it selects"
      caption={`$n$ observations of ${P} Gaussian variables whose true graph is a ring with two chords, standardised so the sample covariance is a correlation matrix. Left: the partial correlation of each of the 45 pairs in the graphical lasso estimate as the penalty $\\lambda$ falls from the largest sample correlation (empty graph) to 2% of it; blue curves are true edges, red curves pairs with no edge. The dashed grey line is the $\\lambda$ chosen by the extended BIC. Drag the line labelled $\\lambda$. Right: the graph at that $\\lambda$; blue edges are correct, red ones false, dashed grey ones missed. Partial correlations are shrunk toward zero at every $\\lambda$, so the curves rise as $\\lambda$ falls.`}
      controls={
        <>
          <NumberField
            label="observations $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[50, 200, 1000]}
          />
          <NumberField
            label="penalty $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.005}
            max={1}
            log
          />
          <NumberField
            label="extended BIC weight $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <Button variant="outline" size="sm" onClick={() => set({ lambda: study.chosen })}>
            Extended BIC λ
          </Button>
        </>
      }
      readouts={[
        { label: 'λ', value: formatNumber(lam) },
        { label: 'edges', value: String(recovery.truePositives + recovery.falsePositives) },
        {
          label: 'true found, false, missed',
          value: `${recovery.truePositives}, ${recovery.falsePositives}, ${recovery.falseNegatives}`,
        },
        { label: 'extended BIC λ', value: formatNumber(study.chosen) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 360}
          narrowAspect={350 / 300}
          build={buildPath}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={lam}
              min={study.alphas[study.alphas.length - 1]}
              max={top}
              label="$\lambda$"
              onChange={(v) => set({ lambda: v })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildGraph} />
      </div>
    </FigureFrame>
  )
}
