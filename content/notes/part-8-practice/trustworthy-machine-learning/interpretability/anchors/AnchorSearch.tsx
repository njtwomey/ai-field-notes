import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, type Layer, lines, type PointSet, points } from 'omai-render/charts'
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
import type { AnchorTrace } from '../_shared/credit-anchors'
import type { AnchorInput } from './anchor.stage'

const fmt = (v: number | undefined, digits = 3) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits }) : '—'
const pct = (v: number) => `${(100 * v).toFixed(1)}%`

/** Keep the last finished result on screen while the next one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Horizontal offset of beam member k of b, so the members of one step sit side by side. */
const offset = (k: number, b: number) => (b <= 1 ? 0 : 0.36 * (k / (b - 1) - 0.5))

/**
 * Anchors for a random forest on the German credit data: the rules kept in the beam at each rule length with their
 * estimated precision and KL confidence bounds (left) and their coverage (right), the anchor accepted, and the table
 * of the search.
 */
export function AnchorSearch() {
  const t = useTokens()
  const { values, set } = useParams({ row: 2, threshold: 0.95, beamSize: 2, bins: 4, trees: 50, seed: 1 })
  const { row, threshold, beamSize, bins, trees, seed } = values

  const stages = useMemo(() => {
    const input: AnchorInput = { row, threshold, beamSize, bins, trees, seed }
    return [
      contentStage<undefined, AnchorTrace>({
        name: 'training the forest and searching for an anchor',
        module: 'anchors/anchor',
        fn: 'searchAnchor',
        input: () => input,
      }),
    ]
  }, [row, threshold, beamSize, bins, trees, seed])
  const job = useJob<AnchorTrace>({ stages, inputs: [row, threshold, beamSize, bins, trees, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const steps = useMemo(() => (result ? result.steps : []), [result])
  const maxLength = Math.max(2, steps.length)
  const accepted = steps.find((s) => s.accepted >= 0)

  const buildPrecision = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      const bx: number[] = []
      const by: number[] = []
      const ex: number[] = []
      const ey: number[] = []
      for (const s of steps)
        s.beam.forEach((b, k) => {
          const x = s.length + offset(k, s.beam.length)
          bx.push(x, x, Number.NaN)
          by.push(b.lower, b.upper, Number.NaN)
          ex.push(x)
          ey.push(b.precision)
        })
      const bars: Curve = { name: 'KL confidence bounds', x: bx, y: by, colour: t.tab0, width: 2 }
      const est: PointSet = { name: 'estimated precision', x: ex, y: ey, colour: t.tab0, size: 7 }
      const lead: Curve = {
        name: 'leading rule',
        x: steps.map((s) => s.length + offset(0, s.beam.length)),
        y: steps.map((s) => s.beam[0]?.precision ?? Number.NaN),
        colour: t.tab0,
        width: 1,
        dash: 'dashed',
      }
      if (ex.length > 0) layers.push(lines([bars, lead]), points([est]))
      if (accepted) {
        const b = accepted.beam[accepted.accepted]
        if (b)
          layers.push(
            points([
              {
                name: 'anchor',
                x: [accepted.length + offset(accepted.accepted, accepted.beam.length)],
                y: [b.precision],
                colour: t.fg,
                symbol: 'diamond',
                size: 11,
              },
            ]),
          )
      }
      return cartesian(layers, {
        figure: fig,
        title: 'precision of the rules in the beam',
        x: { label: 'rule length (predicates)', limits: [0.5, maxLength + 0.5] },
        y: { label: 'precision', limits: [0, 1] },
      })
    },
    [steps, accepted, maxLength, t],
  )

  const buildCoverage = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      const cx: number[] = []
      const cy: number[] = []
      for (const s of steps)
        s.beam.forEach((b, k) => {
          cx.push(s.length + offset(k, s.beam.length))
          cy.push(b.coverage)
        })
      const cov: PointSet = { name: 'coverage', x: cx, y: cy, colour: t.tab1, size: 7 }
      const lead: Curve = {
        name: 'leading rule',
        x: steps.map((s) => s.length + offset(0, s.beam.length)),
        y: steps.map((s) => s.beam[0]?.coverage ?? Number.NaN),
        colour: t.tab1,
        width: 1,
        dash: 'dashed',
      }
      if (cx.length > 0) layers.push(lines([lead]), points([cov]))
      if (accepted) {
        const b = accepted.beam[accepted.accepted]
        if (b)
          layers.push(
            points([
              {
                name: 'anchor',
                x: [accepted.length + offset(accepted.accepted, accepted.beam.length)],
                y: [b.coverage],
                colour: t.fg,
                symbol: 'diamond',
                size: 11,
              },
            ]),
          )
      }
      const top = Math.max(0.1, ...cy)
      return cartesian(layers, {
        figure: fig,
        title: 'coverage of the rules in the beam',
        x: { label: 'rule length (predicates)', limits: [0.5, maxLength + 0.5] },
        y: { label: 'share of training rows covered', limits: [0, Math.ceil(top * 10) / 10] },
      })
    },
    [steps, accepted, maxLength, t],
  )

  const anchor = result?.anchor
  const summary = result
    ? anchor
      ? `IF ${anchor.predicates.join(' AND ')} THEN ${result.prediction}`
      : `No rule reached precision ${fmt(threshold, 2)} with confidence: no anchor for this applicant.`
    : 'Searching…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Anchors for a credit model"
      caption={`A random forest of ${trees} trees, trained on 700 applicants of the German credit data, is the black box; it rates the chosen one of the 300 test applicants as a good or bad credit risk. Each feature is cut into ${bins} quantile bins of the training data, and a predicate fixes a feature to the applicant's bin. At each rule length, every rule in the beam is extended by one predicate, KL-LUCB samples perturbed applicants (training rows with the anchored features redrawn inside their bins) until it can tell the best ${beamSize} candidates from the rest, and those are kept. Blue dots are the estimated precision (left, share of samples on which the forest gives the applicant's class) with KL confidence bounds, and orange dots the coverage (right, share of training rows the rule applies to); the dashed lines follow the leading rule. The search stops when a rule's lower bound reaches the threshold $\\tau$, and the ink diamond marks that anchor. Drag the green horizontal line, or type a value, to change $\\tau$; type an applicant number, the bins, the beam size, the trees or the seed. Applicants the forest rates bad need longer anchors with smaller coverage, and applicant 20 has none.${stale ? ` (Searching: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="applicant (test row)"
            value={row}
            onChange={(v) => set({ row: v })}
            min={0}
            max={299}
            integer
            ladder={[2, 3, 0, 20]}
          />
          <NumberField
            label="precision threshold $\tau$"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.5}
            max={0.99}
            step={0.01}
            ladder={[0.8, 0.9, 0.95]}
          />
          <NumberField
            label="quantile bins per feature"
            value={bins}
            onChange={(v) => set({ bins: v })}
            min={2}
            max={8}
            integer
            ladder={[3, 4, 6]}
          />
          <NumberField
            label="beam size"
            value={beamSize}
            onChange={(v) => set({ beamSize: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 2, 5]}
          />
          <NumberField
            label="trees in the forest"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={5}
            max={200}
            integer
            ladder={[20, 50, 100]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'forest predicts', value: result ? `${result.prediction} (truth: ${result.truth})` : '—' },
        {
          label: 'precision of the anchor',
          value: anchor ? `${fmt(anchor.precision)} (lower bound ${fmt(anchor.lower)})` : '—',
        },
        { label: 'coverage', value: anchor ? pct(anchor.coverage) : '—' },
        { label: 'samples drawn', value: result ? result.samples.toLocaleString('en-GB') : '—' },
        {
          label: 'test rows the anchor covers',
          value: anchor && result ? `${result.testCovered}, ${result.testAgree} given ${result.prediction}` : '—',
        },
        {
          label: 'forest accuracy (majority class)',
          value: result ? `${fmt(result.accuracy, 2)} (${fmt(result.majority, 2)})` : '—',
        },
      ]}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="text-sm font-medium">{summary}</div>
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            aspect={1.3}
            build={buildPrecision}
            overlay={
              <DraggableLine
                colour={t.tab2}
                axis="y"
                value={threshold}
                onChange={(v) => set({ threshold: Math.min(0.99, Math.max(0.5, Math.round(v * 100) / 100)) })}
                min={0.5}
                max={0.99}
                step={0.01}
                label="τ"
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={1.3} build={buildCoverage} />
        </div>
        {result ? (
          <p className="text-xs text-muted-foreground">
            Applicant {result.row}: {result.values.join('; ')}.
          </p>
        ) : null}
        <div className="h-56 overflow-auto rounded border text-xs">
          <table className="w-full border-collapse">
            <thead className="sticky top-0 bg-muted">
              <tr className="text-left">
                <th className="px-2 py-1">length</th>
                <th className="px-2 py-1">rule in the beam</th>
                <th className="px-2 py-1 text-right">precision</th>
                <th className="px-2 py-1 text-right">bounds</th>
                <th className="px-2 py-1 text-right">samples</th>
                <th className="px-2 py-1 text-right">coverage</th>
              </tr>
            </thead>
            <tbody>
              {steps.flatMap((s) =>
                s.beam.map((b, k) => (
                  <tr key={`${s.length}-${k}`} className={k === s.accepted ? 'font-semibold' : undefined}>
                    <td className="px-2 py-1">{k === 0 ? s.length : ''}</td>
                    <td className="px-2 py-1">
                      {b.text}
                      {k === s.accepted ? ' (anchor)' : ''}
                    </td>
                    <td className="px-2 py-1 text-right">{fmt(b.precision)}</td>
                    <td className="px-2 py-1 text-right">
                      [{fmt(b.lower)}, {fmt(b.upper)}]
                    </td>
                    <td className="px-2 py-1 text-right">{b.pulls}</td>
                    <td className="px-2 py-1 text-right">{pct(b.coverage)}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>
      </div>
    </FigureFrame>
  )
}
