import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { CRITERIA_DATASETS, criteriaAgainstK, K_MAX, type CriteriaDataset } from '../_shared/criteria-against-k'

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/**
 * The mean silhouette and the gap statistic of k-means against k on three data sets. Left: both criteria, the gap with
 * error bars of one standard error, and the k each criterion chooses as an ink diamond. Right: the k-means clustering at
 * the k under the draggable line.
 */
export function CriteriaAgainstK() {
  const t = useTokens()
  const { values, set } = useParams({ dataset: 'blobs' as CriteriaDataset, k: 4, references: 20, seed: 1 })
  // About a tenth of a second: k-means eight times plus the gap statistic's reference fits.
  const study = useMemo(
    () => criteriaAgainstK({ dataset: values.dataset, references: values.references, seed: values.seed }),
    [values.dataset, values.references, values.seed],
  )
  const k = Math.min(K_MAX, Math.max(1, Math.round(values.k)))

  const buildCriteria = useCallback(
    (fig: Figure) => {
      const { ks, silhouette, gap, se } = study
      const bars: Curve = {
        name: 'gap ± one standard error',
        x: ks.flatMap((kk) => [kk, kk, NaN]),
        y: ks.flatMap((_, i) => [gap[i] - se[i], gap[i] + se[i], NaN]),
        colour: t.tab1,
        width: 1.5,
      }
      const silKs = ks.filter((kk) => kk > 1)
      const lo = Math.min(0, ...gap.map((g, i) => g - se[i]))
      const hi = Math.max(1, ...gap.map((g, i) => g + se[i]))
      const chosen: PointSet = {
        name: 'chosen $k$',
        x: [study.bestSilhouette, study.bestGap],
        y: [silhouette[study.bestSilhouette - 1], gap[study.bestGap - 1]],
        colour: t.fg,
        symbol: 'diamond',
        size: 14,
      }
      return cartesian(
        [
          lines([
            { name: 'mean silhouette', x: silKs, y: silKs.map((kk) => silhouette[kk - 1]), colour: t.tab0, width: 2 },
            { name: 'gap statistic', x: ks, y: gap, colour: t.tab1, width: 2 },
            bars,
          ]),
          points([
            { name: 'mean silhouette', x: silKs, y: silKs.map((kk) => silhouette[kk - 1]), colour: t.tab0, size: 7 },
            { name: 'gap statistic', x: ks, y: gap, colour: t.tab1, size: 7 },
            chosen,
          ]),
        ],
        {
          figure: fig,
          x: { label: 'number of clusters $k$', limits: [0.5, K_MAX + 0.5], ticks: { interval: 1 } },
          y: { label: 'criterion', limits: [lo - 0.05, hi * 1.08] },
        },
      )
    },
    [study, t],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      const labels = study.labels[k - 1]
      const sets: PointSet[] = Array.from({ length: k }, (_, j) => {
        const idx = labels.flatMap((l, i) => (l === j ? [i] : []))
        return {
          name: `cluster ${j + 1}`,
          x: idx.map((i) => study.x[i][0]),
          y: idx.map((i) => study.x[i][1]),
          colour: slotColour(t, j),
          size: 6,
        }
      }).filter((s) => s.x.length > 0)
      return cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$x_1$' },
        y: { label: '$x_2$' },
      })
    },
    [study, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Silhouette and gap statistic against $k$"
      caption="$k$-means with $k = 1$ to 8 on 200 points, scored by the mean silhouette (blue; undefined at $k = 1$) and the gap statistic (orange, with bars of one standard error $s_k$ over the uniform reference sets). Ink diamonds mark the $k$ each criterion picks: the largest silhouette, and the smallest $k$ with $\mathrm{Gap}(k) \ge \mathrm{Gap}(k + 1) - s_{k+1}$. Drag the red vertical line to see the clustering at any $k$. On the four blobs the silhouette merges the two close blobs and picks 3; the gap statistic picks 4 or 3 depending on the seed. On uniform noise the gap picks $k = 1$, while the silhouette, which cannot return 1, still picks a $k$ with a mean silhouette near 0.4. On the two moons both criteria fail: k-means cannot separate the moons, and the gap rises steadily with $k$ because the moons fill the box less than uniform data do."
      controls={
        <>
          <Select
            label="data"
            value={values.dataset}
            options={CRITERIA_DATASETS}
            onChange={(v) => set({ dataset: v })}
          />
          <NumberField label="$k$ shown" value={k} onChange={(v) => set({ k: v })} min={1} max={K_MAX} integer />
          <NumberField
            label="reference sets $B$"
            value={values.references}
            onChange={(v) => set({ references: v })}
            min={2}
            max={50}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'silhouette picks', value: `k = ${study.bestSilhouette}` },
        { label: 'gap picks', value: `k = ${study.bestGap}` },
        { label: `silhouette at $k$ = ${k}`, value: k === 1 ? 'undefined' : formatNumber(study.silhouette[k - 1]) },
        { label: `gap at $k$ = ${k}`, value: `${formatNumber(study.gap[k - 1])} ± ${formatNumber(study.se[k - 1])}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.1}
          build={buildCriteria}
          overlay={
            <DraggableLine
              colour={t.tab7}
              axis="x"
              value={k}
              min={1}
              max={K_MAX}
              step={1}
              label={`$k$ = ${k}`}
              onChange={(v) => set({ k: Math.round(v) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
