import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { SCORE_GRID, betaMapAt } from '../_shared/betaScores'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/** The log-odds axis of the second panel, and the scores it stands for. */
const Z_LIMIT = 8
const Z_GRID = Array.from({ length: 321 }, (_, i) => -Z_LIMIT + (2 * Z_LIMIT * i) / 320)
const Z_SCORES = Z_GRID.map((z) => 1 / (1 + Math.exp(-z)))

type Shape = {
  readonly a: number
  readonly b: number
  readonly m: number
}
const SHAPES = {
  skewed: { a: 2, b: 0.5, m: 0.5 },
  inverse: { a: 0.5, b: 0.5, m: 0.5 },
  sigmoid: { a: 3, b: 3, m: 0.5 },
  identity: { a: 1, b: 1, m: 0.5 },
} as const satisfies Record<string, Shape>
type ShapeName = keyof typeof SHAPES
const OPTIONS = [
  { value: 'skewed' as const, label: 'skewed' },
  { value: 'inverse' as const, label: 'inverse sigmoid' },
  { value: 'sigmoid' as const, label: 'sigmoid' },
  { value: 'identity' as const, label: 'identity' },
  { value: 'custom' as const, label: 'your own', disabled: true },
]
const INITIAL: Shape & { ends: boolean } = { ...SHAPES.skewed, ends: true }

const close = (u: number, v: number) => Math.abs(u - v) < 1e-9

/** The name of a map's shape, from its parameters. */
function shapeName(a: number, b: number, c: number): string {
  if (a === 0 && b === 0) return 'constant'
  if (!close(a, b)) return a > b ? 'skewed: steeper low end' : 'skewed: steeper high end'
  if (close(a, 1)) return close(c, 0) ? 'identity' : 'identity shifted in log-odds'
  return a > 1 ? 'sigmoid' : 'inverse sigmoid'
}

/**
 * The beta calibration family seen two ways: as a map from score to probability, and as log-odds against log-odds,
 * where a and b are the slopes at the two ends and c is where both end asymptotes cross logit s = 0. Parametrised by
 * a, b and the midpoint m (μ(m) = 1/2), so c = b ln(1 − m) − a ln m.
 */
export function BetaMapShapes() {
  const { values, set } = useParams(INITIAL)
  const { a, b, m, ends } = values
  const c = b * Math.log(1 - m) - a * Math.log(m)
  const preset = ((Object.keys(SHAPES) as ShapeName[]).find(
    (k) => SHAPES[k].a === a && SHAPES[k].b === b && SHAPES[k].m === m,
  ) ?? 'custom') as ShapeName | 'custom'

  const curves = useMemo(() => {
    const map = { a, b, c }
    const mu = betaMapAt(map, SCORE_GRID)
    const muZ = betaMapAt(map, Z_SCORES)
    return {
      mu,
      logOdds: muZ.map((p, i) => {
        // log(p / (1 − p)) straight from the parameters, so the far ends do not round to ±∞.
        const s = Z_SCORES[i] ?? 0.5
        return Number.isFinite(p) ? a * Math.log(s) - b * Math.log1p(-s) + c : Number.NaN
      }),
      // End approximations: μ ≈ e^c s^a near 0 and 1 − μ ≈ e^−c (1 − s)^b near 1.
      low: SCORE_GRID.map((s) => Math.exp(c) * s ** a),
      high: SCORE_GRID.map((s) => 1 - Math.exp(-c) * (1 - s) ** b),
    }
  }, [a, b, c])

  const t = useTokens()
  const buildMap = useCallback(
    (fig: Figure) => {
      const keepLow = SCORE_GRID.map((s, i) => (s < m && (curves.low[i] ?? 2) <= 1 ? (curves.low[i] ?? 0) : Number.NaN))
      const keepHigh = SCORE_GRID.map((s, i) =>
        s > m && (curves.high[i] ?? -1) >= 0 ? (curves.high[i] ?? 0) : Number.NaN,
      )
      return cartesian(
        [
          lines([
            { name: 'identity', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, dash: 'dashed' },
            { name: '$\\mu = 1/2$', x: [0, 1], y: [0.5, 0.5], colour: t.muted, width: 1, dash: 'dotted' },
            ...(ends
              ? [
                  { name: '$e^c s^a$', x: SCORE_GRID, y: keepLow, colour: t.tab4, width: 1.5, dash: 'dashed' as const },
                  {
                    name: '$1 - e^{-c} (1 - s)^b$',
                    x: SCORE_GRID,
                    y: keepHigh,
                    colour: t.tab5,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'beta map $\\mu(s)$', x: SCORE_GRID, y: curves.mu, colour: t.tab2, width: 3 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'score $s$', limits: [0, 1] },
          y: { label: 'calibrated probability $\\mu(s)$', limits: [0, 1] },
        },
      )
    },
    [curves, ends, m, t],
  )
  const buildLogOdds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'identity', x: [-Z_LIMIT, Z_LIMIT], y: [-Z_LIMIT, Z_LIMIT], colour: t.muted, dash: 'dashed' },
            ...(ends
              ? [
                  {
                    name: 'slope $a$',
                    x: [-Z_LIMIT, 0],
                    y: [-a * Z_LIMIT + c, c],
                    colour: t.tab4,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                  {
                    name: 'slope $b$',
                    x: [0, Z_LIMIT],
                    y: [c, b * Z_LIMIT + c],
                    colour: t.tab5,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: '$\\operatorname{logit} \\mu(s)$', x: Z_GRID, y: curves.logOdds, colour: t.tab2, width: 3 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\operatorname{logit} s = \\ln(s / (1 - s))$', limits: [-Z_LIMIT, Z_LIMIT] },
          y: { label: '$\\operatorname{logit} \\mu(s)$', limits: [-Z_LIMIT, Z_LIMIT] },
        },
      ),
    [curves, ends, a, b, c, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a, b and c do"
      caption={
        <MathText
          text={`Left: the beta calibration map $\\mu(s) = \\sigma(a \\ln s - b \\ln(1 - s) + c)$ (green) with the identity (grey, dashed). Right: the same map on the log-odds scale, $\\operatorname{logit} \\mu(s)$ against $\\operatorname{logit} s$. Near $s = 0$ the map behaves like $e^c s^a$ and its log-odds approach a line of slope $a$; near $s = 1$, $1 - \\mu(s)$ behaves like $e^{-c} (1 - s)^b$ and the log-odds approach a line of slope $b$. Both end lines (dashed) pass through $c$ at $\\operatorname{logit} s = 0$. Set $a$ and $b$ in the fields; set the midpoint $m$, where $\\mu(m) = 1/2$, in its field or by dragging the vertical line on the left; $c = b \\ln(1 - m) - a \\ln m$ follows. The opening map has $a = 2$, $b = 0.5$ and $m = 0.5$, so $c = 1.5 \\ln 2 = 1.04$. Below $s = 0.5$ it falls under the identity and hugs zero like $s^2$ ($\\mu(0.1) = 0.029$): it sharpens low scores that are too timid. Near $s = 1$ it bends away from 1 like $1 - (1 - s)^{0.5}$ ($\\mu(0.99) = 0.965$): it softens high scores that are too extreme.`}
        />
      }
      controls={
        <>
          <Choice
            label="shape"
            value={preset}
            options={OPTIONS}
            onChange={(v) => {
              if (v !== 'custom') set(SHAPES[v])
            }}
            width="auto"
          />
          <NumberField label="a" value={a} onChange={(v) => set({ a: v })} min={0} max={6} step={0.05} />
          <NumberField label="b" value={b} onChange={(v) => set({ b: v })} min={0} max={6} step={0.05} />
          <NumberField
            label="midpoint $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={0.02}
            max={0.98}
            step={0.01}
          />
          <Toggle label="end approximations" value={ends} onChange={(v) => set({ ends: v })} />
        </>
      }
      readouts={[
        { label: 'c', value: fmt(c) },
        { label: 'shape', value: shapeName(a, b, c) },
        { label: 'μ(0.1)', value: fmt(betaMapAt({ a, b, c }, [0.1])[0] ?? Number.NaN) },
        { label: 'μ(0.9)', value: fmt(betaMapAt({ a, b, c }, [0.9])[0] ?? Number.NaN) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildMap}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={m}
              onChange={(v) => set({ m: v })}
              min={0.02}
              max={0.98}
              step={0.01}
              label="midpoint $m$"
            />
          }
        />
        <ResponsiveChart square build={buildLogOdds} />
      </div>
    </FigureFrame>
  )
}
