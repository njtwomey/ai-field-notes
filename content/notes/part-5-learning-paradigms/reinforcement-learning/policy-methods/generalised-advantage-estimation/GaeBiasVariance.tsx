import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { advantageStudy, episodeAdvantages } from '../_shared/advantage-study'

const CELLS = 9
const P_RIGHT = 0.6
const GAMMA = 0.95
const LAMBDAS = toFlat(linspace(0, 1, 41))
const snap = (v: number) => Number(Math.min(1, Math.max(0, v)).toFixed(2))

/**
 * GAE on a random walk with a known truth: the squared bias, variance and mean squared error of each step's
 * policy-gradient term against λ, and one episode's advantage estimates at λ = 0, the chosen λ and λ = 1.
 */
export function GaeBiasVariance() {
  const t = useTokens()
  const { values, set } = useParams({ lambda: 0.9, criticError: 0.5, episodes: 300, seed: 1, episode: 0 })
  const { lambda, criticError, episodes, seed, episode } = values
  const study = useMemo(
    () =>
      advantageStudy({ cells: CELLS, pRight: P_RIGHT, gamma: GAMMA, criticError, episodes, seed, lambdas: LAMBDAS }),
    [criticError, episodes, seed],
  )
  const best = LAMBDAS[study.mse.indexOf(Math.min(...study.mse))]
  const ep = study.episodes[Math.min(episode, study.episodes.length - 1)]
  const steps = useMemo(() => ep.rewards.map((_, k) => k), [ep])
  const estimates = useMemo(
    () => ({
      zero: episodeAdvantages(ep, study.critic, GAMMA, 0),
      chosen: episodeAdvantages(ep, study.critic, GAMMA, lambda),
      one: episodeAdvantages(ep, study.critic, GAMMA, 1),
    }),
    [ep, study, lambda],
  )

  const buildStudy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'squared bias', x: LAMBDAS, y: study.bias2, colour: t.tab1 },
            { name: 'variance', x: LAMBDAS, y: study.variance, colour: t.tab0 },
            { name: 'mean squared error', x: LAMBDAS, y: study.mse, colour: t.fg, width: 2.5 },
          ]),
          points([
            {
              name: 'lowest error',
              x: [best],
              y: [Math.min(...study.mse)],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'λ', limits: [0, 1] },
          y: { label: 'per step, gradient term', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [study, best, t],
  )
  const buildEpisode = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'λ = 0', x: steps, y: estimates.zero, colour: t.tab1, markers: true },
            { name: `λ = ${formatNumber(lambda)}`, x: steps, y: estimates.chosen, colour: t.tab0, markers: true },
            { name: 'λ = 1', x: steps, y: estimates.one, colour: t.tab2, markers: true },
          ]),
          points([{ name: 'true A(s, a)', x: steps, y: ep.trueAdvantage, colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'step t of the episode', limits: { kind: 'auto' } },
          y: { label: 'advantage estimate', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [steps, estimates, ep, lambda, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How λ trades bias for variance"
      caption="A random walk of nine cells: each move goes one or two cells left or right, leaving on the left pays −1 and on the right +1, and the policy moves right with probability 0.6 (γ = 0.95). The critic is the true value plus a fixed random error in each cell, of the standard deviation set below. Left: over the sampled episodes, the squared bias and the variance of each step's contribution Â_t ∂ log π(A_t)/∂θ to the policy gradient, against λ. Drag the vertical line to choose λ. With an exact critic the bias is zero for every λ and λ = 0 is best; the larger the critic's error, the larger the best λ. Right: one episode's GAE estimates at λ = 0, the chosen λ and λ = 1 against the true advantages (diamonds). λ = 1 adds the critic's error in V(S_t) to every estimate, a shift that cancels in the gradient."
      controls={
        <>
          <NumberField
            label="λ"
            value={lambda}
            onChange={(v) => set({ lambda: snap(v) })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="critic error (standard deviation)"
            value={criticError}
            onChange={(v) => set({ criticError: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={3000}
            integer
            ladder={[100, 300, 1000, 3000]}
          />
          <NumberField
            label="episode shown"
            value={episode}
            onChange={(v) => set({ episode: v })}
            min={0}
            max={episodes - 1}
            integer
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'λ with the lowest error', value: formatNumber(best) },
        {
          label: 'squared bias, variance at λ',
          value: `${formatNumber(study.bias2[Math.round(lambda * 40)])}, ${formatNumber(study.variance[Math.round(lambda * 40)])}`,
        },
        { label: 'true policy gradient', value: formatNumber(study.gradient) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          build={buildStudy}
          overlay={
            <DraggableLine
              axis="x"
              value={lambda}
              onChange={(x) => set({ lambda: snap(x) })}
              min={0}
              max={1}
              step={0.01}
              label="λ"
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildEpisode} />
      </div>
    </FigureFrame>
  )
}
