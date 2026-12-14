import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cdist } from 'omai-engine/numerics/geometry'
import { Generator } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

const DIMS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
const LOG_DIMS = DIMS.map((d) => Math.log10(d))
const QUERIES = 10
const HIST_RANGE: [number, number] = [0, 3]
const BINS = 30

type Norm = '1' | '2' | 'inf'
const NORMS = [
  { value: '1', label: '$L_1$' },
  { value: '2', label: '$L_2$' },
  { value: 'inf', label: '$L_\\infty$' },
] as const
const METRIC = { '1': 'cityblock', '2': 'euclidean', inf: 'chebyshev' } as const

/** The index of the listed dimension nearest a typed one. */
function parseDim(text: string): number | null {
  const d = Number(text.trim())
  if (!Number.isFinite(d) || d <= 0) return null
  return LOG_DIMS.reduce((b, v, i) => (Math.abs(v - Math.log10(d)) < Math.abs(LOG_DIMS[b] - Math.log10(d)) ? i : b), 0)
}

/** Distances from random queries to n uniform points in the unit cube, for dimensions from 1 to 1000. */
export function DistanceConcentration() {
  const t = useTokens()
  const { values, set } = useParams({ dimIndex: 6, n: 500, norm: '2' as Norm })

  const sim = useMemo(() => {
    const g = new Generator(3)
    return DIMS.map((d) => {
      const pts = toArray(g.uniform([values.n, d])) as number[][]
      const queries = toArray(g.uniform([QUERIES, d])) as number[][]
      // Distances [QUERIES, n] from each query to every point, in the chosen norm.
      const dist = toArray(cdist(queries, pts, METRIC[values.norm])) as number[][]
      const contrasts = dist.map((ds) => {
        const lo = Math.min(...ds)
        return (Math.max(...ds) - lo) / lo
      })
      return { d, contrast: contrasts.reduce((a, v) => a + v, 0) / QUERIES, first: dist[0] }
    })
  }, [values.n, values.norm])

  const chosen = sim[values.dimIndex]
  const scaled = useMemo(() => {
    const mean = chosen.first.reduce((a, v) => a + v, 0) / chosen.first.length
    return chosen.first.map((v) => v / mean)
  }, [chosen])

  const buildContrast = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'relative contrast', x: LOG_DIMS, y: sim.map((s) => s.contrast), colour: t.tab0 }]),
          points([
            {
              name: 'chosen d',
              x: [Math.log10(chosen.d)],
              y: [chosen.contrast],
              colour: t.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        { figure: fig, x: { label: '$\\log_{10} d$' }, y: { label: '$(\\max - \\min) / \\min$', scale: 'log' } },
      ),
    [sim, chosen, t],
  )

  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Distances beyond three times the mean go into the last bin; each point weighs 1/n, so bars are fractions.
          histogram(
            scaled.map((v) => Math.min(v, HIST_RANGE[1] - 1e-9)),
            {
              bins: BINS,
              range: HIST_RANGE,
              weights: scaled.map(() => 1 / scaled.length),
              name: 'fraction of points',
              colour: t.tab0,
              opacity: 0.8,
            },
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'distance / mean distance', limits: HIST_RANGE },
          y: { label: 'fraction' },
        },
      ),
    [scaled, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Distances concentrate as dimension grows"
      caption="Points uniform in the unit cube $[0, 1]^d$. Left: the relative contrast (farthest − nearest) / nearest distance from a random query, averaged over 10 queries, on a logarithmic scale against $\log_{10} d$; the ink diamond marks the chosen $d$. It falls roughly like $1/\sqrt{d}$. Right: the distances from one query at the chosen $d$, divided by their mean. In two dimensions they spread from near 0 to twice the mean; in a thousand dimensions nearly every point is at almost the same distance, so the nearest neighbour is barely nearer than the farthest. The $L_1$ norm keeps somewhat more contrast than $L_2$, and $L_\infty$ less."
      controls={
        <>
          <NumberField
            label="dimension $d$"
            value={values.dimIndex}
            onChange={(v) => set({ dimIndex: v })}
            min={0}
            max={DIMS.length - 1}
            step={1}
            integer
            format={(v) => String(DIMS[v])}
            draftText={(v) => String(DIMS[v])}
            parse={parseDim}
            ladder={DIMS.map((_, i) => i)}
          />
          <NumberField
            label="points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            step={50}
            integer
          />
          <Choice label="norm" value={values.norm} options={NORMS} onChange={(v) => set({ norm: v })} />
        </>
      }
      readouts={[
        { label: '$d$', value: String(chosen.d) },
        { label: 'relative contrast', value: formatNumber(chosen.contrast) },
        { label: 'nearest / mean', value: formatNumber(Math.min(...scaled)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 320} build={buildContrast} />
        <ResponsiveChart aspect={360 / 320} build={buildHist} />
      </div>
    </FigureFrame>
  )
}
