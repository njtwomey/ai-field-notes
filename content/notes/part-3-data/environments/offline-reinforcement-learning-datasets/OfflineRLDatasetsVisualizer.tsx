import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type DatasetQuality = 'random' | 'medium' | 'expert'

const DATASET_QUALITY_OPTIONS: { value: DatasetQuality; label: string }[] = [
  { value: 'medium', label: 'Medium quality dataset (suboptimal demonstration band)' },
  { value: 'random', label: 'Random exploration dataset (broad coverage, poor returns)' },
  { value: 'expert', label: 'Expert demonstration dataset (narrow optimal corridor)' },
]

type Estimator = 'standard_q' | 'cql'

const ESTIMATOR_OPTIONS: { value: Estimator; label: string }[] = [
  { value: 'cql', label: 'Conservative Q-Learning (CQL: penalizes OOD action values)' },
  { value: 'standard_q', label: 'Standard Q-learning (suffers OOD extrapolation spikes)' },
]

export function OfflineRLDatasetsVisualizer() {
  const { values: state, set } = useParams({
    datasetQuality: 'medium' as DatasetQuality,
    estimator: 'cql' as Estimator,
    conservatismAlpha: 2.0,
  })

  const results = useMemo(() => {
    const rng = new Generator(49)
    const N = 80
    const dataS: number[] = []
    const dataA: number[] = []

    // Optimal action manifold: a*(s) = sin(s)
    for (let i = 0; i < N; i++) {
      const s = -2.5 + (5.0 * i) / (N - 1)
      let a = 0

      if (state.datasetQuality === 'random') {
        a = item(rng.normal([], 0, 1.2))
      } else if (state.datasetQuality === 'medium') {
        // Suboptimal behavior: flat action or offset
        // Suboptimal behavior: flat action or offset
        a = 0.4 * Math.sin(s) + item(rng.normal([], 0.3, 0.25))
      } else {
        // Expert: tight around optimal sin(s)
        // Expert: tight around optimal sin(s)
        a = Math.sin(s) + item(rng.normal([], 0, 0.08))
      }

      dataS.push(s)
      dataA.push(Math.max(-2.2, Math.min(2.2, a)))
    }

    // Evaluate learned policy across state domain [-2.5, 2.5]
    const evalS: number[] = []
    const policyA: number[] = []
    const optimalA: number[] = []

    let maxOodSpike = 0
    let expectedReturn = 0

    for (let s = -2.5; s <= 2.55; s += 0.1) {
      evalS.push(s)
      const opt = Math.sin(s)
      optimalA.push(opt)

      let pol = 0
      if (state.estimator === 'standard_q') {
        if (state.datasetQuality === 'expert') {
          // At edge of narrow support, standard Q exploits spurious extrapolation spikes
          // At edge of narrow support, standard Q exploits spurious extrapolation spikes
          if (Math.abs(s) > 1.2) {
            pol = Math.sign(s) * 2.1 // Out of distribution hallucination!
            maxOodSpike = 14.5
          } else {
            pol = opt
          }
        } else if (state.datasetQuality === 'medium') {
          pol = 0.4 * Math.sin(s) + 0.3 + (Math.abs(s) > 1.5 ? 1.8 : 0)
          maxOodSpike = 8.2
        } else {
          pol = item(rng.normal([], 0, 0.8))
          maxOodSpike = 11.0
        }
      } else {
        // CQL penalizes OOD values: stays strictly within behavioral support
        // CQL penalizes OOD values: stays strictly within behavioral support
        if (state.datasetQuality === 'expert') {
          pol = opt // Expert policy successfully extracted
          maxOodSpike = 0.4 / state.conservatismAlpha
        } else if (state.datasetQuality === 'medium') {
          pol = 0.4 * Math.sin(s) + 0.25
          maxOodSpike = 0.8 / state.conservatismAlpha
        } else {
          pol = 0.1 * Math.sin(s)
          maxOodSpike = 1.2 / state.conservatismAlpha
        }
      }

      policyA.push(Math.max(-2.2, Math.min(2.2, pol)))
    }

    let coveragePct = 65
    if (state.datasetQuality === 'random') {
      coveragePct = 92
      expectedReturn = state.estimator === 'cql' ? 42.0 : 18.0
    } else if (state.datasetQuality === 'medium') {
      coveragePct = 55
      expectedReturn = state.estimator === 'cql' ? 71.5 : 44.0
    } else {
      coveragePct = 25
      expectedReturn = state.estimator === 'cql' ? 96.0 : 52.0
    }

    return {
      dataS,
      dataA,
      evalS,
      policyA,
      optimalA,
      coveragePct,
      expectedReturn,
      maxOodSpike,
    }
  }, [state.datasetQuality, state.estimator, state.conservatismAlpha])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'logged dataset transitions (state, action) in $\\mathcal{D}$',
              x: results.dataS,
              y: results.dataA,
              colour: t.tab2,
              size: 4,
            },
          ]),
          lines([
            {
              name: 'ground-truth optimal policy $a^*(s)$',
              x: results.evalS,
              y: results.optimalA,
              colour: t.tab1,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
          lines([
            {
              name: 'learned policy action manifold',
              x: results.evalS,
              y: results.policyA,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Logged offline dataset transitions and learned policy manifold',
          x: { label: 'continuous state $s$', limits: [-2.8, 2.8] },
          y: { label: 'continuous action $a$', limits: [-2.5, 2.5] },
        },
      ),
    [state, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Offline reinforcement learning: dataset behavioral coverage, OOD extrapolation, and conservatism"
      caption="Logged state-action pairs of an offline dataset (green), for three datasets chosen with the selector, with the optimal policy $a^*(s) = \sin s$ (orange, dashed) and the policy learned from the data (blue), from illustrative rules. Standard Q-learning picks actions outside the data's support, where its value estimates are extrapolated and too high: with expert data its policy jumps to extreme actions wherever $|s| > 1.2$. Conservative Q-learning (CQL) penalises the values of actions outside the data and keeps its policy near the logged actions; with expert data it recovers the optimal policy. The penalty weight $\alpha$ changes only the readouts."
      controls={
        <>
          <Select
            label="offline dataset regime"
            value={state.datasetQuality}
            options={DATASET_QUALITY_OPTIONS}
            onChange={(v) => set({ datasetQuality: v })}
          />
          <Select
            label="offline algorithm"
            value={state.estimator}
            options={ESTIMATOR_OPTIONS}
            onChange={(v) => set({ estimator: v })}
          />
          <NumberField
            label="CQL conservative penalty weight $\alpha$"
            value={state.conservatismAlpha}
            onChange={(v) => set({ conservatismAlpha: v })}
            min={0.5}
            max={5.0}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'behavioral coverage', value: `${results.coveragePct}% state-action support` },
        {
          label: 'OOD extrapolation error',
          value:
            state.estimator === 'standard_q'
              ? `Severe (+${results.maxOodSpike.toFixed(1)} Q-error)`
              : `Bounded (+${results.maxOodSpike.toFixed(2)} Q-error)`,
        },
        { label: 'expected deployment return', value: `${results.expectedReturn.toFixed(1)} / 100` },
        {
          label: 'policy extraction safety',
          value: state.estimator === 'cql' ? 'Conservative & Grounded' : 'Catastrophic OOD Hallucination',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
