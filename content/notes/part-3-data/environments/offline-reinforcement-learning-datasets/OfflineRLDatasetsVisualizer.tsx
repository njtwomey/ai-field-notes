import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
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
    const rng = new Generator(keyFromPath(49))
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
        a = 0.4 * Math.sin(s) + item(rng.normal([], 0.3, 0.25))
      } else {
        // Expert: tight around optimal sin(s)
        a = Math.sin(s) + item(rng.normal([], 0, 0.08))
      }

      dataS.push(s)
      dataA.push(Math.max(-2.2, Math.min(2.2, a)))
    }

    // Evaluate the learned policy across the state domain [-2.5, 2.5]. Standard Q-learning acts greedily on values
    // that are extrapolated, and too high, outside the data; CQL's penalty of weight alpha pulls the policy from that
    // greedy action back to the behaviour policy's mean action by the factor 1 / (1 + alpha).
    const behaviour = (s: number) =>
      state.datasetQuality === 'random' ? 0 : state.datasetQuality === 'medium' ? 0.4 * Math.sin(s) + 0.3 : Math.sin(s)
    const evalS: number[] = []
    const policyA: number[] = []
    const optimalA: number[] = []
    for (let i = 0; i <= 50; i++) {
      const s = -2.5 + i * 0.1
      evalS.push(s)
      const opt = Math.sin(s)
      optimalA.push(opt)

      let greedy: number
      if (state.datasetQuality === 'expert') {
        // At the edge of the narrow support, the greedy policy exploits spurious extrapolation spikes
        greedy = Math.abs(s) > 1.2 ? Math.sign(s) * 2.1 : opt
      } else if (state.datasetQuality === 'medium') {
        greedy = 0.4 * Math.sin(s) + 0.3 + (Math.abs(s) > 1.5 ? 1.8 : 0)
      } else {
        greedy = item(rng.normal([], 0, 0.8))
      }
      const pol =
        state.estimator === 'standard_q'
          ? greedy
          : behaviour(s) + (greedy - behaviour(s)) / (1 + state.conservatismAlpha)
      policyA.push(Math.max(-2.2, Math.min(2.2, pol)))
    }

    // Read the summaries off the drawn data: the logged actions at states within 0.1 of each evaluated state
    const nearby = (s: number) => dataA.filter((_, j) => Math.abs(dataS[j] - s) <= 0.1)
    // Coverage: the share of states at which some logged action is within 0.3 of the optimal action
    const coveragePct =
      (100 * evalS.filter((s, i) => nearby(s).some((a) => Math.abs(a - optimalA[i]) <= 0.3)).length) / evalS.length
    // Out-of-distribution gap: the largest distance from the policy's action to the nearest logged action
    const maxOodGap = Math.max(
      ...evalS
        .map((s, i) => Math.min(...nearby(s).map((a) => Math.abs(a - policyA[i])), Infinity))
        .filter(Number.isFinite),
    )
    // Return: 100 times the mean per-step reward exp(-(a - a*)^2)
    const expectedReturn =
      (100 * policyA.reduce((sum, a, i) => sum + Math.exp(-((a - optimalA[i]) ** 2)), 0)) / policyA.length

    return {
      dataS,
      dataA,
      evalS,
      policyA,
      optimalA,
      coveragePct,
      expectedReturn,
      maxOodGap,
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
      caption="Logged state-action pairs of an offline dataset (green), for three datasets chosen with the selector, with the optimal policy $a^*(s) = \sin s$ (orange, dashed) and the policy learned from the data (blue), from illustrative rules. Standard Q-learning picks actions outside the data's support, where its value estimates are extrapolated and too high: with expert data its policy jumps to extreme actions wherever $|s| > 1.2$. Conservative Q-learning (CQL) penalises the values of actions outside the data with weight $\alpha$, which here pulls the greedy action back towards the logged actions by the factor $1 / (1 + \alpha)$; the larger $\alpha$, the closer the policy stays to the data, and with expert data it approaches the optimal policy. The readouts are read off the plot: the share of states whose logged actions include one within 0.3 of optimal, the largest distance from the policy to a logged action at a nearby state, and the return as 100 times the mean reward $e^{-(a - a^*)^2}$ over the states."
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
        { label: 'states with a near-optimal logged action', value: `${results.coveragePct.toFixed(0)}%` },
        { label: 'largest gap from a logged action', value: results.maxOodGap.toFixed(2) },
        { label: 'expected deployment return', value: `${results.expectedReturn.toFixed(1)} / 100` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
