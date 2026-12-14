import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import type { WeightPrior } from 'omai-engine/mixture'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { toArray } from 'omai-engine/tensor'
import { polygonBlobs, PRIOR_OPTIONS, variationalFit } from '../_shared/bayesian-mixture'

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/** A component counts as used when it holds at least one point in expectation. */
const USED = 1

/**
 * A variational Bayesian Gaussian mixture with more components than clusters. Left: the points coloured by their most
 * probable component, with the 2σ ellipse of every used component. Right: the expected mixing weight of each
 * component, largest first.
 */
export function VariationalWeights() {
  const t = useTokens()
  const { values, set } = useParams({
    prior: 'dirichlet_distribution' as WeightPrior,
    concentration: 0.01,
    clusters: 5,
    components: 12,
    seed: 1,
  })
  const data = useMemo(() => polygonBlobs(values.clusters, 50, values.seed), [values.clusters, values.seed])
  const fit = useMemo(
    () => variationalFit(data, values.components, values.prior, values.concentration, values.seed),
    [data, values.components, values.prior, values.concentration, values.seed],
  )
  const used = fit.occupancy.map((o) => o >= USED)
  const nUsed = used.filter(Boolean).length
  // Components ordered by weight, largest first; each keeps its colour slot from that order.
  const order = useMemo(() => fit.weights.map((_, k) => k).sort((a, b) => fit.weights[b] - fit.weights[a]), [fit])
  const slot = useMemo(() => {
    const s = new Array<number>(order.length)
    order.forEach((k, r) => (s[k] = r))
    return s
  }, [order])

  const buildScatter = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = order.flatMap((k) => {
        const idx = data.flatMap((_, i) => (fit.labels[i] === k ? [i] : []))
        return idx.length
          ? [
              {
                name: `component ${slot[k] + 1}`,
                x: idx.map((i) => data[i][0]),
                y: idx.map((i) => data[i][1]),
                colour: slotColour(t, slot[k]),
                size: 6,
              },
            ]
          : []
      })
      const rings: Curve[] = order
        .filter((k) => used[k])
        .map((k) => {
          const ring = toArray(
            covarianceEllipse(fit.means[k], fit.covariances[k], { nStd: 2, points: 64 }).points,
          ) as number[][]
          return {
            name: `component ${slot[k] + 1}`,
            x: [...ring.map((p) => p[0]), ring[0][0]],
            y: [...ring.map((p) => p[1]), ring[0][1]],
            colour: slotColour(t, slot[k]),
            width: 2,
          }
        })
      return cartesian([...(sets.length ? [points(sets)] : []), ...(rings.length ? [lines(rings)] : [])], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$x_1$' },
        y: { label: '$x_2$' },
      })
    },
    [data, fit, order, slot, used, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) => {
      const ranks = order.map((_, r) => r + 1)
      const heights = order.map((k) => fit.weights[k])
      const bins = (rs: number[]) => rs.flatMap((r) => [r - 0.4, r + 0.4])
      const usedRanks = ranks.filter((_, r) => used[order[r]])
      const emptyRanks = ranks.filter((_, r) => !used[order[r]])
      return cartesian(
        [
          ...(usedRanks.length
            ? [
                histogram(usedRanks, {
                  bins: bins(usedRanks),
                  weights: usedRanks.map((r) => heights[r - 1]),
                  name: 'used',
                  colour: t.tab0,
                  opacity: 1,
                }),
              ]
            : []),
          ...(emptyRanks.length
            ? [
                histogram(emptyRanks, {
                  bins: bins(emptyRanks),
                  weights: emptyRanks.map((r) => heights[r - 1]),
                  name: 'empty',
                  colour: t.muted,
                  opacity: 1,
                }),
              ]
            : []),
          lines([
            {
              name: 'equal weights $1/K$',
              x: [0.5, ranks.length + 0.5],
              y: [1 / values.components, 1 / values.components],
              colour: t.muted,
              width: 1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'component, by weight', limits: [0.5, ranks.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'expected mixing weight', limits: [0, Math.max(0.3, ...heights) * 1.05] },
        },
      )
    },
    [fit, order, used, values.components, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unneeded components empty out"
      caption="Round blobs of 50 points on a regular polygon, fitted by variational inference with more mixture components than blobs, from a $k$-means start. Left: the points coloured by their most probable component, with a two-standard-deviation ellipse for each component in use. Right: the expected mixing weights, largest first; blue bars are components in use, grey bars are components holding less than one point in expectation, which the fit has switched off, and the dashed grey line is the equal weight $1/K$. On the default five blobs, the finite Dirichlet prior keeps one component per blob for concentrations up to 3 and switches off the other seven. From about 5 upwards the concentration acts as that many pseudo-points in every component, and the fit splits blobs to fill all twelve. The Dirichlet-process prior spreads its concentration over an infinite sequence of components with decreasing expected weights; on the five blobs it uses five components at every concentration from 0.001 to 1000. With one blob, or with eight, neither prior finds the true number exactly: the fit stops at a local optimum of the variational bound."
      controls={
        <>
          <Select
            label="weight prior"
            value={values.prior}
            options={PRIOR_OPTIONS}
            onChange={(v) => set({ prior: v })}
          />
          <NumberField
            label="concentration $\alpha_0$"
            value={values.concentration}
            onChange={(v) => set({ concentration: v })}
            min={0.001}
            max={1000}
            step={0.001}
            ladder={[0.001, 0.01, 0.1, 1, 10, 100]}
          />
          <NumberField
            label="blobs"
            value={values.clusters}
            onChange={(v) => set({ clusters: v })}
            min={1}
            max={8}
            integer
          />
          <NumberField
            label="components $K$"
            value={values.components}
            onChange={(v) => set({ components: v })}
            min={2}
            max={20}
            integer
            ladder={[4, 8, 12, 20]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'components used', value: `${nUsed} of ${values.components}` },
        { label: 'blobs', value: String(values.clusters) },
        { label: 'largest weight', value: formatNumber(fit.weights[order[0]]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
