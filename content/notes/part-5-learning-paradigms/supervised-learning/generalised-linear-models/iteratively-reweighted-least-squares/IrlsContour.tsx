import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, contours, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  Player,
  ResponsiveChart,
  inBox,
  usePlayback,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { inverseLink, type LinkName } from '../_shared/glm'
import { OVERLAP, SEPARABLE, devianceSurface, irlsTrace } from '../_shared/irls-trace'

type DataName = 'overlap' | 'separable'

const B0 = Array.from({ length: 61 }, (_, i) => -3 + (6 * i) / 60)
const B1 = Array.from({ length: 61 }, (_, i) => -1.5 + (6 * i) / 60)
const X_GRID = Array.from({ length: 81 }, (_, i) => -2.5 + (5 * i) / 80)
const LINKS = [
  { value: 'logit' as LinkName, label: 'logit (canonical: Newton)' },
  { value: 'probit' as LinkName, label: 'probit (Fisher scoring)' },
  { value: 'cloglog' as LinkName, label: 'complementary log-log (Fisher scoring)' },
]
const DATA = [
  { value: 'overlap' as DataName, label: 'overlapping classes' },
  { value: 'separable' as DataName, label: 'separable classes' },
]

const round = (v: number) => Math.round(v * 20) / 20
const list = (v: readonly number[]) => v.map((u) => formatNumber(u, { digits: 3 })).join(', ')

/** IRLS iterates on the deviance contours of a five-point binary regression, with each step's weights. */
export function IrlsContour() {
  const t = useTokens()
  const { values, set } = useParams({
    link: 'logit' as LinkName,
    data: 'overlap' as DataName,
    b0: 0,
    b1: 0,
  })
  const data = values.data === 'overlap' ? OVERLAP : SEPARABLE
  const surface = useMemo(() => devianceSurface(data, values.link, B0, B1), [data, values.link])
  const levels = useMemo(() => {
    const low = Math.min(...surface.flat())
    return [0.25, 0.5, 1, 2, 4, 8, 16].map((l) => low + l)
  }, [surface])
  const trace = useMemo(
    () => irlsTrace(data, values.link, [values.b0, values.b1]),
    [data, values.link, values.b0, values.b1],
  )
  const n = trace.steps.length
  const playback = usePlayback(n, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(playback.frame, n - 1)
  const step = trace.steps[k]
  const inv = useMemo(() => inverseLink(values.link), [values.link])

  const buildContour = useCallback(
    (fig: Figure) => {
      const b0s = trace.steps.map((s) => s.beta[0])
      const b1s = trace.steps.map((s) => s.beta[1])
      return cartesian(
        [
          contours(surface, { x: B0, y: B1, levels, colour: t.muted, labels: false, name: 'deviance contours' }),
          lines([
            { name: 'all iterates', x: b0s, y: b1s, colour: t.muted, width: 1 },
            { name: `iterates 0 to ${k}`, x: b0s.slice(0, k + 1), y: b1s.slice(0, k + 1), colour: t.tab1, width: 2.5 },
          ]),
          points([
            // Later iterates grey like their path; the ones reached so far orange like theirs.
            ...(k + 1 < b0s.length ? [{ x: b0s.slice(k + 1), y: b1s.slice(k + 1), colour: t.muted, size: 5 }] : []),
            { x: b0s.slice(0, k + 1), y: b1s.slice(0, k + 1), colour: t.tab1, size: 6 },
            ...(step
              ? [
                  {
                    name: `iterate ${k}`,
                    x: [step.beta[0]],
                    y: [step.beta[1]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'intercept β₀', limits: [-3, 3] },
          y: { label: 'slope β₁', limits: [-1.5, 4.5] },
        },
      )
    },
    [surface, levels, trace, k, step, t],
  )

  const buildData = useCallback(
    (fig: Figure) => {
      const curve = step ? X_GRID.map((x) => inv(step.beta[0] + step.beta[1] * x)) : []
      return cartesian(
        [
          lines([
            { name: `fitted P(y = 1), iterate ${k}`, x: step ? X_GRID : [], y: curve, colour: t.tab1, width: 2.5 },
          ]),
          points([
            {
              name: 'data, area ∝ IRLS weight',
              x: data.x,
              y: data.y,
              sizes: step ? step.weights : data.x.map(() => 1),
              sizeRange: [4, 22],
              colour: t.tab0,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'dose x', limits: [-2.5, 2.5] },
          y: { label: 'y and fitted probability', limits: [-0.08, 1.08] },
        },
      )
    },
    [data, step, inv, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="IRLS on the deviance surface"
      playback={playback}
      caption={
        <>
          Left: contours of the deviance of a binary regression of five outcomes on a dose, over the intercept and the
          slope, and the IRLS iterates from the start (drag the first point to move it). Right: the data, each point
          drawn with area proportional to its IRLS weight at the current iterate, and the fitted probability curve. With
          the canonical logit link each step is a Newton step; the probit and complementary log-log links use the
          expected information instead. With separable classes the deviance falls towards 0 as the slope grows without
          bound, and the iterates leave the chart.
        </>
      }
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="link" value={values.link} options={LINKS} onChange={(v) => set({ link: v })} />
            <Choice label="data" value={values.data} options={DATA} onChange={(v) => set({ data: v })} width="auto" />
          </div>
          <Player controller={playback} stamp={(v) => `iterate ${v}`} />
        </div>
      }
      readouts={[
        {
          label: `β at iterate ${k}`,
          value: step
            ? `(${formatNumber(step.beta[0], { digits: 4 })}, ${formatNumber(step.beta[1], { digits: 4 })})`
            : '–',
        },
        { label: 'deviance', value: step ? formatNumber(step.deviance, { digits: 4 }) : '–' },
        { label: 'weights w', value: step ? list(step.weights) : '–' },
        { label: 'working response z', value: step ? list(step.working) : '–' },
        {
          label: 'status',
          value: trace.converged ? `converged after ${n - 1} steps` : `not converged in ${n - 1} steps`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildContour}
          overlay={
            <DraggablePoints
              points={[[values.b0, values.b1]]}
              constrain={inBox([-2.9, 2.9], [-1.4, 4.4])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ b0: round(p[0]), b1: round(p[1]) })
              }}
              colour={t.tab2}
              labels={['start of IRLS']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildData} />
      </div>
    </FigureFrame>
  )
}
