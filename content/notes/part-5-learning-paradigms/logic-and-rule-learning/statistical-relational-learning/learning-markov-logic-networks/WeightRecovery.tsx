import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { RecoveryInput, RecoveryResult } from './weight-recovery.stage'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')
const LABELS = ['smokes → cancer', 'friends → same smoking', 'friends (unit)']
const YLIM: [number, number] = [-2.5, 4]
const clamp = (v: number) => Math.min(YLIM[1] + 1, Math.max(YLIM[0] - 1, v))

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Weights of the smokers network over three people recovered from worlds sampled exactly from it: maximum
 * pseudo-likelihood against exact maximum likelihood, as the number of training worlds grows.
 */
export function WeightRecovery() {
  const t = useTokens()
  const { values, set } = useParams({ w1: 1.5, w2: 1.1, w3: -1, draws: 4, ridge: 0, seed: 1 })
  const { w1, w2, w3, draws, ridge, seed } = values

  const stages = useMemo(() => {
    const input: RecoveryInput = { weights: [w1, w2, w3], draws, ridge, seed }
    return [
      contentStage<undefined, RecoveryResult>({
        name: 'sampling worlds and fitting weights',
        module: 'learning-markov-logic-networks/weight-recovery',
        fn: 'weightRecovery',
        input: () => input,
      }),
    ]
  }, [w1, w2, w3, draws, ridge, seed])
  const job = useJob<RecoveryResult>({ stages, inputs: [w1, w2, w3, draws, ridge, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      const x = result ? result.sizes : []
      const opacity = stale ? 0.5 : 1
      return cartesian(
        [
          ...(result
            ? [
                band(
                  result.pseudo.map((s, f) => ({
                    name: `pseudo-likelihood range: ${LABELS[f]}`,
                    x,
                    lower: s.lo.map(clamp),
                    upper: s.hi.map(clamp),
                    colour: slots[f],
                    opacity: 0.15 * opacity,
                  })),
                ),
              ]
            : []),
          lines([
            ...[w1, w2, w3].map((w, f) => ({
              name: `true weight: ${LABELS[f]}`,
              x: [2, 1500],
              y: [w, w],
              colour: t.fg,
              width: 1,
              dash: 'dotted' as const,
            })),
            ...(result ? result.pseudo : []).map((s, f) => ({
              name: `pseudo-likelihood: ${LABELS[f]}`,
              x,
              y: s.mean.map(clamp),
              colour: slots[f],
              width: 2.5,
              opacity,
            })),
            ...(result ? result.exact : []).map((s, f) => ({
              name: `exact likelihood: ${LABELS[f]}`,
              x,
              y: s.mean.map(clamp),
              colour: slots[f],
              width: 1.5,
              dash: 'dashed' as const,
              opacity,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training worlds (three people each)', scale: 'log', limits: [2, 1500] },
          y: { label: 'estimated weight', limits: YLIM },
        },
      )
    },
    [result, stale, t, w1, w2, w3],
  )

  const last = (v: number[] | undefined) => (v && v.length ? v[v.length - 1] : undefined)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recovering Markov logic weights from sampled worlds"
      caption={`A Markov logic network over three people with three formulas: smokes(X) → cancer(X), friends(X, Y) → (smokes(X) ↔ smokes(Y)) and the unit formula friends(X, Y), whose weight sets how many friendships there are. Each draw samples 1,000 complete worlds exactly from the network with the true weights (ink dotted lines), then fits the weights to the first 3, 10, 30, 100, 300 and 1,000 worlds. Solid lines: the mean over the draws of the maximum pseudo-likelihood estimate, with its smallest-to-largest range shaded. Dashed lines: the mean of the exact maximum-likelihood estimate, which enumerates all 32,768 worlds for the partition function. Both converge on the true weights; with a handful of worlds a formula that no grounding violates gets a weight that runs off the chart, which a ridge penalty prevents. Computed in the worker by L-BFGS.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="true weight: smokes → cancer"
            value={w1}
            onChange={(v) => set({ w1: v })}
            min={-3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="true weight: friends → same smoking"
            value={w2}
            onChange={(v) => set({ w2: v })}
            min={-3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="true weight: friends (unit)"
            value={w3}
            onChange={(v) => set({ w3: v })}
            min={-3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="draws"
            value={draws}
            onChange={(v) => set({ draws: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[2, 4, 8]}
          />
          <NumberField
            label="ridge penalty"
            value={ridge}
            onChange={(v) => set({ ridge: v })}
            min={0}
            max={1}
            step={0.001}
            ladder={[0, 0.003, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        ...LABELS.map((l, f) => ({
          label: `${l}: pseudo / exact at 1,000 worlds`,
          value: `${fmt(last(result?.pseudo[f]?.mean))} / ${fmt(last(result?.exact[f]?.mean))}`,
        })),
        { label: 'friends atoms true', value: fmt(result?.friendRate) },
        { label: 'people who smoke', value: fmt(result?.smokeRate) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
