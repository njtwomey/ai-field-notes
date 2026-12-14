import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { chi2Cut, detect, maskingScene, tally, type Detector } from '../_shared/outlierScenes'

const DETECTOR_OPTIONS: { value: Detector; label: string }[] = [
  { value: 'classical', label: 'Mahalanobis, sample mean and covariance' },
  { value: 'mcd', label: 'Mahalanobis, minimum covariance determinant' },
  { value: 'knn', label: 'mean distance to k nearest neighbours' },
  { value: 'lof', label: 'local outlier factor' },
  { value: 'iforest', label: 'isolation forest' },
]

/** Split points into x and y arrays by a mask. */
function pick(x: number[][], keep: (i: number) => boolean) {
  const xs: number[] = []
  const ys: number[] = []
  x.forEach((r, i) => {
    if (keep(i)) {
      xs.push(r[0] ?? 0)
      ys.push(r[1] ?? 0)
    }
  })
  return { x: xs, y: ys }
}

export function OutlierDetectionExplorer() {
  const { values, set } = useParams({
    detector: 'classical' as Detector,
    clusterSize: 15,
    k: 5,
    support: 0.75,
    psi: 256,
    fraction: 0.17,
    seed: 4,
  })

  const scene = useMemo(() => maskingScene(values.seed, values.clusterSize), [values.seed, values.clusterSize])

  const result = useMemo(() => {
    const d = detect(values.detector, scene.x, {
      k: values.k,
      fraction: values.fraction,
      seed: values.seed,
      support: values.support,
      psi: values.psi,
    })
    const truth = scene.truth
    return {
      ...d,
      counts: tally(d.flagged, truth),
      kept: pick(scene.x, (i) => !d.flagged[i] && !truth[i]),
      hits: pick(scene.x, (i) => d.flagged[i] && truth[i]),
      falseAlarms: pick(scene.x, (i) => d.flagged[i] && !truth[i]),
      misses: pick(scene.x, (i) => !d.flagged[i] && truth[i]),
    }
  }, [scene, values.detector, values.k, values.fraction, values.seed, values.support, values.psi])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const layer = (name: string, p: { x: number[]; y: number[] }, colour: string, size: number) =>
        p.x.length > 0 ? [points([{ name, x: p.x, y: p.y, colour, size }])] : []
      return cartesian(
        [
          ...(result.ellipse.x.length > 0
            ? [
                lines([
                  {
                    name: 'cut-off ellipse',
                    x: result.ellipse.x,
                    y: result.ellipse.y,
                    colour: t.fg,
                    width: 1.5,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          ...layer('kept inliers', result.kept, t.tab0, 5),
          ...layer('flagged outliers', result.hits, t.tab1, 6),
          ...layer('false alarms', result.falseAlarms, t.tab2, 6),
          ...(result.misses.x.length > 0
            ? [
                points([
                  {
                    name: 'missed outliers',
                    x: result.misses.x,
                    y: result.misses.y,
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 7,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'feature 1', limits: [-4, 4.5] },
          y: { label: 'feature 2', limits: [-4, 4] },
        },
      )
    },
    [result, t],
  )

  const mahalanobis = values.detector === 'classical' || values.detector === 'mcd'
  const rule = mahalanobis
    ? `D² > ${chi2Cut().toFixed(2)} (97.5% of χ²₂)`
    : `top ${Math.round(values.fraction * 100)}% of scores`
  const c = result.counts

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Masking and swamping under five detectors"
      caption="Eighty inliers (a dense cluster of 50 and a sparse cluster of 30), one isolated outlier at $(-2.5, 2.5)$ and a tight cluster of planted outliers at $(3.2, -2.5)$, 15 by default. The two Mahalanobis detectors flag squared distances above the 97.5% quantile of $\chi^2_2$, 7.38, and draw that ellipse dashed; the other three flag the highest fraction of scores. Orange points are flagged outliers, green points are inliers flagged by mistake (swamping) and ink diamonds are outliers that were missed (masking). At the defaults the sample covariance stretches over the cluster and flags none of the 16 outliers, not even the isolated one; the minimum covariance determinant with support 0.75 flags all 16 and one inlier. The k-nearest-neighbour distance and the local outlier factor flag 1 of 16 at $k = 5$, and the k-nearest-neighbour distance flags all 16 at $k = 25$. The isolation forest flags 8 of 16 when each tree sees all 96 rows and 16 of 16 on subsamples of $\psi = 16$."
      controls={
        <>
          <Select
            label="detector"
            value={values.detector}
            options={DETECTOR_OPTIONS}
            onChange={(v) => set({ detector: v })}
          />
          <NumberField
            label="outliers in the cluster"
            value={values.clusterSize}
            onChange={(v) => set({ clusterSize: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 9, 15, 20]}
          />
          {values.detector === 'mcd' && (
            <NumberField
              label="support fraction $h / N$"
              value={values.support}
              onChange={(v) => set({ support: v })}
              min={0.5}
              max={0.95}
              step={0.05}
              ladder={[0.55, 0.75, 0.9]}
            />
          )}
          {(values.detector === 'knn' || values.detector === 'lof') && (
            <NumberField
              label="neighbours $k$"
              value={values.k}
              onChange={(v) => set({ k: v })}
              min={2}
              max={40}
              step={1}
              integer
              ladder={[5, 10, 20, 30]}
            />
          )}
          {values.detector === 'iforest' && (
            <NumberField
              label="subsample size $\psi$ (capped at $N$)"
              value={values.psi}
              onChange={(v) => set({ psi: v })}
              min={8}
              max={256}
              step={1}
              integer
              ladder={[16, 32, 64, 256]}
            />
          )}
          {!mahalanobis && (
            <NumberField
              label="flagged fraction"
              value={values.fraction}
              onChange={(v) => set({ fraction: v })}
              min={0.02}
              max={0.5}
              step={0.01}
              ladder={[0.05, 0.17, 0.25]}
            />
          )}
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
        { label: 'rule', value: rule },
        { label: 'outliers flagged', value: `${c.hits} of ${c.outliers}` },
        { label: 'missed (masking)', value: `${c.misses}` },
        { label: 'false alarms (swamping)', value: `${c.falseAlarms} of 80` },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
