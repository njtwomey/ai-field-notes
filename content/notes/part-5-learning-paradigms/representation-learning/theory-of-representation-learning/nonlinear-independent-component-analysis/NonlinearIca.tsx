import { useCallback, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { TclInput, TclResult } from '../_shared/nonlinear-ica'

/** Points drawn per panel (every k-th observation). */
const SHOWN = 800
const LIMIT = 4.5

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R | undefined): R | undefined {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A column, standardised to mean 0 and standard deviation 1. */
function standardised(rows: readonly number[][], j: number, absolute = false): number[] {
  const v = rows.map((r) => (absolute ? Math.abs(r[j]) : r[j]))
  const mean = v.reduce((a, b) => a + b, 0) / v.length
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length) || 1
  return v.map((a) => (a - mean) / sd)
}

/** Every k-th pair inside the plotting box, so the panels stay light and no point is drawn off the axes. */
function thin(x: readonly number[], y: readonly number[]): { x: number[]; y: number[] } {
  const step = Math.max(1, Math.floor(x.length / SHOWN))
  const keep = { x: [] as number[], y: [] as number[] }
  for (let i = 0; i < x.length; i += step) {
    if (Math.abs(x[i]) <= LIMIT && Math.abs(y[i]) <= LIMIT) {
      keep.x.push(x[i])
      keep.y.push(y[i])
    }
  }
  return keep
}

/**
 * Time-contrastive learning on a toy nonlinear mixture of two Laplace sources whose scales change between segments:
 * the sources, the observations, and the first source's absolute value against what TCL and linear ICA recover.
 */
export function NonlinearIca() {
  const t = useTokens()
  const { values, set } = useParams({
    layers: 2,
    segments: 16,
    epochs: 40,
    learningRate: 0.03,
    shuffled: false as boolean,
    seed: 1,
  })

  const stages = useMemo(() => {
    const input: TclInput = { ...values, perSegment: 128 }
    return [
      contentStage<undefined, TclResult>({
        name: 'training the segment classifier',
        module: 'theory-of-representation-learning/_shared/nonlinear-ica',
        fn: 'tcl',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<TclResult>({ stages, inputs: [values] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined, undefined)
  const stale = job.phase === 'running'
  const opacity = stale ? 0.25 : 0.6

  const panels = useMemo(() => {
    if (!run) return undefined
    const s1 = standardised(run.sources, 0)
    const s2 = standardised(run.sources, 1)
    const target = standardised(run.sources, 0, true)
    return {
      sources: thin(s1, s2),
      observed: thin(
        run.observed.map((r) => r[0]),
        run.observed.map((r) => r[1]),
      ),
      tcl: thin(target, standardised(run.tcl, 0)),
      linear: thin(target, standardised(run.linear, 0, true)),
    }
  }, [run])

  const scatter = useCallback(
    (fig: Figure, sets: { x: number[]; y: number[]; colour: string; name: string }[], x: string, y: string) =>
      cartesian([points(sets.filter((s) => s.x.length > 0).map((s) => ({ ...s, size: 3, opacity })))], {
        figure: fig,
        aspect: 'equal',
        x: { label: x, limits: [-LIMIT, LIMIT] },
        y: { label: y, limits: [-LIMIT, LIMIT] },
      }),
    [opacity],
  )
  const buildSources = useCallback(
    (fig: Figure) =>
      scatter(
        fig,
        panels ? [{ ...panels.sources, colour: t.tab0, name: 'sources' }] : [],
        '$s_1$ (standardised)',
        '$s_2$',
      ),
    [panels, scatter, t],
  )
  const buildObserved = useCallback(
    (fig: Figure) =>
      scatter(fig, panels ? [{ ...panels.observed, colour: t.tab1, name: 'observations' }] : [], '$x_1$', '$x_2$'),
    [panels, scatter, t],
  )
  const buildRecovered = useCallback(
    (fig: Figure) =>
      scatter(
        fig,
        panels
          ? [
              { ...panels.linear, colour: t.tab3, name: '|linear ICA component|' },
              { ...panels.tcl, colour: t.tab2, name: 'TCL component' },
            ]
          : [],
        '$|s_1|$ (standardised)',
        'recovered component (standardised)',
      ),
    [panels, scatter, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Time-contrastive learning recovers nonlinearly mixed sources"
      caption={`Two independent Laplace sources, 128 draws in each of the segments, with each source's scale drawn afresh for every segment (left). An invertible network mixes them: rotations by random angles with a leaky ReLU (slope 0.2) between consecutive rotations, so one layer is a linear mixture (middle). TCL trains a two-hidden-layer network with an absolute-value output, followed by a multinomial logistic regression, to predict each observation's segment, then runs FastICA on the two features. Right: the absolute first source against the matched TCL component and against the absolute value of the matched component of FastICA on the observations. With one layer both methods succeed. With two or more layers linear ICA falls short, while at the default seed TCL still lines up with the source; some seeds fall short at the same settings. Shuffling the segment labels removes the nonstationarity and TCL fails, while the classifier sits at chance.${
        stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="mixing layers"
            value={values.layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={4}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="segments"
            value={values.segments}
            onChange={(v) => set({ segments: v })}
            min={2}
            max={32}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={5}
            max={160}
            integer
            ladder={[10, 20, 40, 80]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <Toggle label="shuffle segment labels" value={values.shuffled} onChange={(v) => set({ shuffled: v })} />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'segment accuracy (chance)',
          value: run ? `${formatNumber(run.accuracy)} (${formatNumber(1 / run.input.segments)})` : '—',
        },
        {
          label: 'TCL $|\\corr|$ with $|s_1|$, $|s_2|$',
          value: run ? run.tclCorrelation.map((v) => formatNumber(v)).join(', ') : '—',
        },
        {
          label: 'linear ICA $|\\corr|$ with $|s_1|$, $|s_2|$',
          value: run ? run.linearCorrelation.map((v) => formatNumber(v)).join(', ') : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart square build={buildSources} />
        <ResponsiveChart square build={buildObserved} />
        <ResponsiveChart square build={buildRecovered} />
      </div>
    </FigureFrame>
  )
}
