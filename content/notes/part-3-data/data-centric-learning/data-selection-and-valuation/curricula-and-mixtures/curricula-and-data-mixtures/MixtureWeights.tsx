import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { epochsPerDomain, temperatureWeights, unimaxWeights } from '../_shared/mixtures'

const DOMAINS = ['web', 'code', 'academic', 'maths']
/** Unique tokens per domain, in billions. */
const SIZES = [1000, 200, 50, 10]

/** Sampling weights and epochs per domain under proportional, temperature and UniMax sampling. */
export function MixtureWeights() {
  const { values, set } = useParams({ temperature: 3, maxEpochs: 4, budget: 1000 })
  const { temperature, maxEpochs, budget } = values
  const t = useTokens()

  const methods = useMemo(() => {
    const proportional = temperatureWeights(SIZES, 1)
    const tempered = temperatureWeights(SIZES, temperature)
    const unimax = unimaxWeights(SIZES, budget, maxEpochs)
    return [
      { name: 'proportional ($T = 1$)', weights: proportional, colour: t.tab0 },
      { name: `temperature $T = ${formatNumber(temperature)}$`, weights: tempered, colour: t.tab1 },
      { name: `UniMax, $N = ${maxEpochs}$`, weights: unimax, colour: t.tab2 },
    ].map((m) => ({ ...m, epochs: epochsPerDomain(m.weights, SIZES, budget) }))
  }, [temperature, maxEpochs, budget, t])

  const buildShares = useCallback(
    (f: Figure) =>
      cartesian(
        [
          bars(
            DOMAINS,
            methods.map((m) => ({ name: m.name, values: m.weights, colour: m.colour })),
          ),
        ],
        {
          figure: f,
          title: 'share of training tokens',
          x: { label: 'domain' },
          y: { label: 'sampling weight $\\alpha_k$', limits: [0, 1] },
        },
      ),
    [methods],
  )

  const buildEpochs = useCallback(
    (f: Figure) =>
      cartesian(
        [
          bars(
            DOMAINS,
            methods.map((m) => ({ name: m.name, values: m.epochs, colour: m.colour })),
          ),
        ],
        {
          figure: f,
          title: 'passes over each domain',
          x: { label: 'domain' },
          y: { label: 'epochs $\\alpha_k D / U_k$' },
        },
      ),
    [methods],
  )

  const tempered = methods[1]
  const unimax = methods[2]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mixture weights and the repetition they cause"
      caption={`Four domains with 1000, 200, 50 and 10 billion unique tokens, and a training budget of $D = ${formatNumber(budget)}$ billion tokens. Left: the share of training tokens each domain receives under each scheme; right: the number of passes over each domain. Proportional sampling ($T = 1$) gives maths ${formatNumber(100 * (methods[0]?.weights[3] ?? 0))}% of the tokens. Temperature sampling raises each size to the power $1/T$ before normalising: it raises the share of small domains and, with it, the number of passes over them. UniMax spreads the budget as evenly as it can over the domains, with no domain repeated more than $N$ times; the share a capped domain cannot use goes to the larger ones. Muennighoff et al. found up to about four epochs nearly as useful as fresh data.`}
      controls={
        <>
          <NumberField
            label="temperature T"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={1}
            max={20}
            step={0.5}
            ladder={[1, 2, 3.33, 5, 10]}
          />
          <NumberField
            label="UniMax cap N (epochs)"
            value={maxEpochs}
            onChange={(v) => set({ maxEpochs: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 2, 4, 8]}
          />
          <NumberField
            label="budget D"
            unit="B tokens"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={50}
            max={20000}
            step={50}
            ladder={[250, 1000, 4000, 15000]}
          />
        </>
      }
      readouts={[
        {
          label: 'maths share (temperature / UniMax)',
          value: `${formatNumber(tempered?.weights[3] ?? 0)} / ${formatNumber(unimax?.weights[3] ?? 0)}`,
        },
        {
          label: 'maths epochs (temperature / UniMax)',
          value: `${formatNumber(tempered?.epochs[3] ?? 0)} / ${formatNumber(unimax?.epochs[3] ?? 0)}`,
        },
        {
          label: 'web epochs (temperature / UniMax)',
          value: `${formatNumber(tempered?.epochs[0] ?? 0)} / ${formatNumber(unimax?.epochs[0] ?? 0)}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildShares} />
        <ResponsiveChart aspect={1.2} build={buildEpochs} />
      </div>
    </FigureFrame>
  )
}
