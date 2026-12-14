import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { demandTruth, monotoneStudy, PRICE_GRID, PRICE_RANGE } from '../_shared/monotone'

const MODELS = ['free', 'non-increasing in price']

/**
 * A free and a price-constrained boosted model on noisy demand data: their partial dependence on price, and the
 * individual curves of twelve weeks.
 */
export function MonotoneDemand() {
  const t = useTokens()
  const { values, set } = useParams({ noise: 1.5, n: 200, rounds: 100, depth: 3, rate: 0.1, seed: 1 })
  const run = useMemo(() => monotoneStudy(values), [values])
  const colours = useMemo(() => [t.tab0, t.tab1], [t])

  const buildPd = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'weeks (training)', x: run.price, y: run.demand, colour: t.muted, size: 3 }]),
          lines([
            {
              name: 'true mean demand',
              x: PRICE_GRID,
              y: PRICE_GRID.map(demandTruth),
              colour: t.fg,
              width: 1.2,
              dash: 'dashed',
            },
            { name: 'partial dependence, free', x: PRICE_GRID, y: run.pdFree, colour: colours[0], width: 2 },
            {
              name: 'partial dependence, constrained',
              x: PRICE_GRID,
              y: run.pdConstrained,
              colour: colours[1],
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'price', limits: PRICE_RANGE }, y: { label: 'weekly demand' } },
      ),
    [run, t, colours],
  )

  const buildIce = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run.ice.flatMap((curves, k) =>
              curves.map((c, r) => ({
                name: r === 0 ? `one week's curve, ${MODELS[k]}` : undefined,
                x: PRICE_GRID,
                y: c,
                colour: colours[k],
                width: 0.8,
                opacity: 0.7,
              })),
            ),
          ),
        ],
        { figure: fig, x: { label: 'price', limits: PRICE_RANGE }, y: { label: 'predicted demand' } },
      ),
    [run, colours],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A monotone constraint on price"
      caption={`Weekly demand falls with price $p$ as $12 - 4\\log p$, plus 2 in promotion weeks, plus Gaussian noise of standard deviation ${values.noise}. Two boosted models (${values.rounds} trees of depth ${values.depth}, learning rate ${values.rate}) are fitted to the same ${values.n} weeks; the second constrains every tree to be non-increasing in price. Their trees are revived as omai gradient-boosting models and their partial dependence is omai's partialDependence. Left: the training weeks (grey), the partial dependence on price of the free model (blue) and the constrained model (orange), and the true mean demand (dashed ink). Right: the individual curves of twelve weeks in the same colours: each is one week's prediction as its price alone varies. The free model's curves rise in places, so for some weeks a higher price predicts more demand; the constrained curves never rise. Raise the noise to see the free model chase it.`}
      controls={
        <>
          <NumberField
            label="noise standard deviation"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={4}
            step={0.1}
          />
          <NumberField
            label="training weeks $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={500}
            step={1}
            integer
            ladder={[50, 200, 500]}
          />
          <NumberField
            label="boosting rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={400}
            step={1}
            integer
            ladder={[10, 100, 300]}
          />
          <NumberField
            label="tree depth"
            value={values.depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={6}
            step={1}
            integer
            ladder={[1, 3, 6]}
          />
          <NumberField
            label="learning rate $\nu$"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'test MSE, free', value: formatNumber(run.testMse[0]) },
        { label: 'test MSE, constrained', value: formatNumber(run.testMse[1]) },
        { label: 'noise variance', value: formatNumber(values.noise ** 2) },
        { label: 'grid steps where the free partial dependence rises', value: String(run.rises) },
        { label: "largest rise in a week's curve, free", value: formatNumber(run.worstRise[0]) },
        { label: "largest rise in a week's curve, constrained", value: formatNumber(run.worstRise[1]) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={4 / 3} build={buildPd} />
        <ResponsiveChart aspect={4 / 3} build={buildIce} />
      </div>
    </FigureFrame>
  )
}
