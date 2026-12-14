import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { loessFit, spanCriteria, type Degree } from '../_shared/loess'

const GRID = Array.from(toFlat(linspace(0, 1, 201)))
const SPANS = Array.from(toFlat(linspace(0.1, 1, 37)))
const NOISE = 0.3
const truth = (x: number) => Math.sin(2 * Math.PI * x)
type DegreeKey = '1' | '2'
type Criterion = 'aicc' | 'gcv'
const DEGREES: { value: DegreeKey; label: string }[] = [
  { value: '1', label: 'linear' },
  { value: '2', label: 'quadratic' },
]
const CRITERIA: { value: Criterion; label: string }[] = [
  { value: 'aicc', label: 'AICc' },
  { value: 'gcv', label: 'GCV' },
]

export function SpanChoice() {
  const t = useTokens()
  const { values: p, set } = useParams({
    span: 0.75,
    degree: '2' as DegreeKey,
    criterion: 'aicc' as Criterion,
    n: 80,
    seed: 0,
  })
  const degree = Number(p.degree) as Degree

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, p.seed))
    const x = Array.from({ length: p.n }, () => item(r.uniform([]))).sort((a, b) => a - b)
    return { x, y: x.map((xi) => truth(xi) + NOISE * item(r.normal([]))) }
  }, [p.n, p.seed])

  const scores = useMemo(() => spanCriteria(data.x, data.y, SPANS, degree), [data, degree])
  const values = scores.map((s) => s[p.criterion])
  const best = values.indexOf(Math.min(...values))
  const fit = useMemo(() => loessFit(data.x, data.y, GRID, p.span, degree, 0), [data, p.span, degree])
  const current = useMemo(() => spanCriteria(data.x, data.y, [p.span], degree)[0], [data, p.span, degree])

  const setSpan = (v: number) => set({ span: Math.round(Math.min(1, Math.max(0.1, v)) * 40) / 40 })

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0, size: 5, opacity: 0.7 }]),
          lines([
            { name: 'true curve', x: GRID, y: GRID.map(truth), colour: t.muted, dash: 'dashed', width: 1 },
            { name: 'LOESS', x: GRID, y: fit.curve, colour: t.tab2 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      ),
    [data, fit, t],
  )

  const buildScore = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: p.criterion === 'aicc' ? 'AICc' : 'GCV', x: SPANS, y: values, colour: t.tab3 }]),
          points([{ name: 'minimum', x: [SPANS[best]], y: [values[best]], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'span $\\alpha$', limits: [0.1, 1] },
          y: { label: p.criterion === 'aicc' ? 'AICc' : 'GCV' },
        },
      ),
    [values, best, p.criterion, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing the LOESS span"
      caption="LOESS fits (green) of noisy $\sin(2\pi x)$ (data blue, truth dashed grey) without robustness iterations. Drag the vertical line in the lower panel to set the span $\alpha$; the amber curve is the chosen criterion and the ink diamond marks the span that minimises it. Both criteria trade the residual sum of squares against the effective degrees of freedom, the trace of the smoother matrix. A local quadratic has less bias, so its best span is wider than a local line's, at a similar number of degrees of freedom."
      controls={
        <>
          <NumberField
            label="span $\alpha$"
            value={p.span}
            onChange={(v) => set({ span: v })}
            min={0.1}
            max={1}
            step={0.025}
          />
          <Choice
            label="local polynomial"
            value={p.degree}
            options={DEGREES}
            onChange={(v) => set({ degree: v })}
            width="auto"
          />
          <Choice
            label="criterion"
            value={p.criterion}
            options={CRITERIA}
            onChange={(v) => set({ criterion: v })}
            width="auto"
          />
          <NumberField
            label="points $n$"
            integer
            value={p.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={200}
            ladder={[40, 80, 160]}
          />
          <NumberField label="seed" integer value={p.seed} onChange={(v) => set({ seed: v })} min={0} />
        </>
      }
      readouts={[
        { label: 'effective df', value: formatNumber(current.edf) },
        { label: 'GCV', value: formatNumber(current.gcv) },
        { label: 'AICc', value: formatNumber(current.aicc) },
        { label: 'best span', value: formatNumber(SPANS[best]) },
        { label: 'df at the best span', value: formatNumber(scores[best].edf) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildFit} />
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={2}
          build={buildScore}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={p.span}
              onChange={setSpan}
              min={0.1}
              max={1}
              step={0.025}
              label="α"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
