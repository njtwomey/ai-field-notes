import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { type ChainInput, type ChainResult, DEPENDENCE, type MethodCurve } from './chains.stage'

type Metric = 'subset' | 'hamming'
const METRICS = [
  { value: 'subset' as Metric, label: 'subset accuracy' },
  { value: 'hamming' as Metric, label: 'Hamming loss' },
]

/**
 * Binary relevance, the six classifier chains and their ensemble on three labels where label 3 is, with probability
 * "dependence", the AND of labels 1 and 2: held-out subset accuracy or Hamming loss against the dependence, and every
 * method at the chosen dependence.
 */
export function ChainOrder() {
  const t = useTokens()
  const { values, set } = useParams({ dependence: 1, metric: 'subset' as Metric, n: 400, noise: 0.5, seed: 1 })
  const { dependence, metric, n, noise, seed } = values

  const input = useMemo((): ChainInput => ({ n, noise, seed }), [n, noise, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, ChainResult>({
        name: 'fitting binary relevance and six chains at each dependence',
        module: 'binary-relevance-and-classifier-chains/chains',
        fn: 'chainStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ChainResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ChainResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const stale = job.phase === 'running'

  const at = Math.max(0, Math.min(DEPENDENCE.length - 1, Math.round(dependence * 10)))
  const colourOf = useCallback(
    (m: MethodCurve) =>
      m.position === 'last'
        ? t.tab1
        : m.position === 'middle'
          ? t.tab4
          : m.position === 'first'
            ? t.tab2
            : m.name === 'binary relevance'
              ? t.tab0
              : t.fg,
    [t],
  )
  const valueOf = useCallback(
    (m: MethodCurve, k: number) => (metric === 'subset' ? m.subset[k] : m.hamming[k]),
    [metric],
  )
  const label = metric === 'subset' ? 'subset accuracy (held out)' : 'Hamming loss (held out)'
  // Subset accuracy runs to 0.8 so the dependence handle's label at the top sits above the curves (they reach ~0.7).
  const limits: [number, number] = metric === 'subset' ? [0.45, 0.8] : [0.1, 0.25]

  const buildCurves = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = run
        ? run.methods.map((m) => ({
            name: m.position === 'none' ? m.name : `chain ${m.name}`,
            x: run.dependence,
            y: run.dependence.map((_, k) => valueOf(m, k)),
            colour: colourOf(m),
            width: m.position === 'none' ? 2.5 : 1.5,
            dash: m.name.startsWith('ensemble') ? ('dashed' as const) : ('solid' as const),
            opacity: stale ? 0.4 : 1,
          }))
        : [{ name: 'binary relevance', x: [], y: [], colour: t.tab0 }]
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'dependence (share of rows where label 3 = label 1 AND label 2)', limits: [0, 1] },
        y: { label, limits },
      })
    },
    [run, valueOf, colourOf, label, limits, stale, t],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const methods = run ? run.methods : []
      const names = methods.map((m) =>
        m.name === 'binary relevance' ? 'BR' : m.name.startsWith('ensemble') ? 'ECC' : m.name,
      )
      const groups = (['none-br', 'last', 'middle', 'first', 'none-ecc'] as const).map((g) => {
        const member = (m: MethodCurve) =>
          g === 'none-br'
            ? m.name === 'binary relevance'
            : g === 'none-ecc'
              ? m.name.startsWith('ensemble')
              : m.position === g
        const first = methods.find(member)
        return {
          name:
            g === 'none-br'
              ? 'binary relevance'
              : g === 'none-ecc'
                ? 'ensemble of chains'
                : `label 3 ${g} in the chain`,
          values: methods.map((m) => (member(m) ? valueOf(m, at) : 0)),
          colour: first ? colourOf(first) : t.muted,
        }
      })
      return cartesian(names.length > 0 ? [bars(names, groups, { stacked: true })] : [], {
        figure: fig,
        legend: false,
        // Every bar named: the chains share colours in pairs, so a skipped label leaves its bar unnamed.
        x: { ticks: { interval: 0, fontSize: 10 } },
        y: { label, limits },
      })
    },
    [run, valueOf, colourOf, at, label, limits, t],
  )

  const methods = run ? run.methods : []
  const chains = methods.filter((m) => m.position !== 'none')
  const better = metric === 'subset' ? (a: number, b: number) => a > b : (a: number, b: number) => a < b
  const best = chains.reduce<MethodCurve | undefined>(
    (acc, m) => (acc === undefined || better(valueOf(m, at), valueOf(acc, at)) ? m : acc),
    undefined,
  )
  const worst = chains.reduce<MethodCurve | undefined>(
    (acc, m) => (acc === undefined || better(valueOf(acc, at), valueOf(m, at)) ? m : acc),
    undefined,
  )
  const fmt = (m: MethodCurve | undefined) => (m ? formatNumber(valueOf(m, at), { digits: 3 }) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Binary relevance against classifier chains in every order"
      caption={`Three labels on three standard-normal features: label 1 is $x_1 + \\text{noise} > 0$, label 2 is $x_2 + \\text{noise} > 0$, and label 3 is, on a share of rows set by the dependence, label 1 AND label 2, otherwise $x_3 + \\text{noise} > 0$. Every method uses logistic regression as its binary classifier, trained on ${n} rows and scored on 2000 held-out rows. Left: the chosen metric against the dependence for binary relevance (blue), the six chain orders coloured by where label 3 sits (orange last, pink middle, green first) and the ensemble of the six chains (dashed ink). Right: every method at the chosen dependence; drag the vertical line on the left, or type a value, to choose it. At dependence 0 every method scores about the same. As the dependence grows, chains that predict label 3 last pull ahead in subset accuracy, because label 3 is a linear function of the earlier labels but not of the features; chains that predict it first gain less, and the ensemble sits between.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="dependence"
            value={dependence}
            onChange={(v) => set({ dependence: v })}
            min={0}
            max={1}
            step={0.1}
            ladder={[0, 0.5, 1]}
          />
          <Choice label="metric" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} width="auto" />
          <NumberField
            label="training rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={2000}
            integer
            ladder={[100, 400, 1600]}
          />
          <NumberField
            label="label noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1.5}
            step={0.05}
            ladder={[0.25, 0.5, 1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'binary relevance', value: fmt(methods[0]) },
        { label: best ? `best chain (${best.name})` : 'best chain', value: fmt(best) },
        { label: worst ? `worst chain (${worst.name})` : 'worst chain', value: fmt(worst) },
        { label: 'ensemble of the six chains', value: fmt(methods[methods.length - 1]) },
      ]}
    >
      <div className="grid w-full gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.3}
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={DEPENDENCE[at]}
              onChange={(x) => set({ dependence: Math.round(Math.max(0, Math.min(1, x)) * 10) / 10 })}
              min={0}
              max={1}
              step={0.1}
              label="dependence"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildBars} />
      </div>
    </FigureFrame>
  )
}
