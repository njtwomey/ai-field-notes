import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { AdaptResult } from '../_shared/adaptation'
import { percent, pointsOf } from '../_shared/figure-helpers'

const N = 120
const LABELS = ['source only', 'CORAL', 'MMD']
type Runs = { ys: number[]; yt: number[]; runs: AdaptResult[] }
const NONE: Runs = { ys: [], yt: [], runs: [] }

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** One run's learnt features of both domains on their first two principal axes. */
function FeaturePanel(props: { run: AdaptResult | undefined; label: string; ys: number[]; yt: number[] }) {
  const t = useTokens()
  const { run, label, ys, yt } = props
  const build = useCallback(
    (fig: Figure) => {
      const sets = run
        ? [0, 1].flatMap((c) => [
            {
              name: c === 0 ? 'source' : undefined,
              ...pointsOf(run.sourceFeatures, ys, c),
              colour: t.tab0,
              size: 5,
              opacity: 0.6,
              symbol: (c === 0 ? 'circle' : 'triangle') as 'circle' | 'triangle',
            },
            {
              name: c === 0 ? 'target' : undefined,
              ...pointsOf(run.targetFeatures, yt, c),
              colour: t.tab1,
              size: 5,
              opacity: 0.6,
              symbol: (c === 0 ? 'circle' : 'triangle') as 'circle' | 'triangle',
            },
          ])
        : []
      return cartesian(
        [points(sets.filter((s) => s.x.length > 0).map(({ name, ...s }) => (name === undefined ? s : { name, ...s })))],
        {
          figure: fig,
          aspect: 'equal',
          title: label,
          x: { label: 'feature axis 1' },
          y: { label: 'feature axis 2' },
        },
      )
    },
    [run, label, ys, yt, t],
  )
  return <ResponsiveChart square build={build} />
}

/**
 * The features that one network learns on rotated two moons when trained on the source alone, with a CORAL loss and
 * with an MMD loss, each projected on the first two principal axes of the pooled features.
 */
export function AlignmentFeatures() {
  const { values, set } = useParams({ angle: 30, coralWeight: 100, mmdWeight: 1, steps: 250, seed: 1 })
  const { angle, coralWeight, mmdWeight, steps, seed } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, Runs>({
        name: 'training three networks',
        module: 'domain-adaptation/_shared/adapt-runs',
        fn: 'alignmentRuns',
        input: () => ({
          angle,
          share: 0.5,
          n: N,
          steps,
          rate: 0.01,
          seed,
          weights: { coral: coralWeight, mmd: mmdWeight },
        }),
      }),
    ],
    [angle, coralWeight, mmdWeight, steps, seed],
  )
  const job = useJob<Runs>({ stages, inputs: [stages] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const runs = result.runs

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learnt features before and after alignment"
      caption="One network (two tanh layers of 16 units) trained on labelled source moons and unlabelled target moons rotated by the chosen angle. Each panel shows the 16 learnt features of every point on the first two principal axes of the pooled features: blue for source, orange for target, circles for class 0 and triangles for class 1. CORAL matches the feature covariances and MMD the kernel mean embeddings; the readouts give both statistics on all 16 features, and the target accuracy."
      controls={
        <>
          <NumberField
            label="rotation (degrees)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={90}
            step={5}
          />
          <NumberField
            label="CORAL weight"
            value={coralWeight}
            onChange={(v) => set({ coralWeight: v })}
            min={0}
            max={5000}
            step={10}
            ladder={[10, 100, 1000]}
          />
          <NumberField
            label="MMD weight"
            value={mmdWeight}
            onChange={(v) => set({ mmdWeight: v })}
            min={0}
            max={20}
            step={0.1}
            ladder={[0.3, 1, 5]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 250, 500]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={LABELS.flatMap((l, i) => {
        const r = runs[i]
        return [
          { label: 'MMD², ' + l, value: r ? formatNumber(r.featureMmd) : '…' },
          { label: 'CORAL loss, ' + l, value: r ? formatNumber(r.featureCoral) : '…' },
          { label: 'target accuracy, ' + l, value: percent(r?.targetAccuracy) },
        ]
      })}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        {LABELS.map((l, i) => (
          <FeaturePanel key={l} run={runs[i]} label={l} ys={result.ys} yt={result.yt} />
        ))}
      </div>
    </FigureFrame>
  )
}
