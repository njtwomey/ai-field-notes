import { useCallback, useEffect, useMemo, useState } from 'react'
import { bars, cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { cellShapes, grid, pointsOf } from '../_shared/figure-helpers'
import { ESTIMATORS, K, type LabelShiftStudy, SWEEP_SIZES } from '../_shared/label-shift'

const BOX = { x: [-4.5, 4.5] as const, y: [-3.5, 5.5] as const }
const GRID = grid(BOX.x, BOX.y, 46, 46)
const CLASSES = Array.from({ length: K }, (_, k) => `class ${k + 1}`)

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** Three shares as "a · b · c". */
const triple = (v: readonly number[] | undefined) => (v ? v.map((x) => formatNumber(x)).join(' · ') : '…')

/** Total-variation distance between two share vectors. */
const tv = (p: readonly number[], q: readonly number[]) => p.reduce((s, v, i) => s + Math.abs(v - (q[i] ?? 0)), 0) / 2

/**
 * Estimating the target class shares under label shift: a multinomial logistic regression trained on balanced source
 * classes scores an unlabelled target with other shares; classify and count, black-box shift estimation and EM
 * estimate the shares, and their error is swept over the target sample size.
 */
export function LabelShiftEstimates() {
  const t = useTokens()
  const { values, set } = useParams({
    share1: 0.7,
    share2: 0.2,
    share3: 0.1,
    separation: 2,
    temperature: 1,
    recalibrate: false as boolean,
    drift: 0,
    sourceSize: 1000,
    targetSize: 500,
    seed: 1,
  })
  const { share1, share2, share3, separation, temperature, recalibrate, drift, sourceSize, targetSize, seed } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, LabelShiftStudy>({
        name: 'estimating the target shares',
        module: 'domain-adaptation/_shared/label-shift',
        fn: 'labelShiftRun',
        input: () => ({
          separation,
          targetShares: [share1, share2, share3],
          temperature,
          recalibrate,
          drift,
          sourceSize,
          targetSize,
          seed,
          grid: GRID.points,
        }),
      }),
    ],
    [share1, share2, share3, separation, temperature, recalibrate, drift, sourceSize, targetSize, seed],
  )
  const job = useJob<LabelShiftStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const classColours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])
  const estimatorColours = useMemo(() => [t.tab5, t.tab3, t.tab4], [t])

  const buildScatter = useCallback(
    (fig: Figure) => {
      const styles = Object.fromEntries(
        classColours.map((colour, k) => [k, { name: `predicted ${CLASSES[k]}`, colour, opacity: stale ? 0.06 : 0.14 }]),
      )
      const sets = study
        ? classColours.map((colour, k) => ({
            name: `target, ${CLASSES[k]}`,
            ...pointsOf(study.targetX, study.targetY, k),
            colour,
            size: 4,
          }))
        : []
      return cartesian(
        [
          ...(study && study.gridClass.length > 0 ? [polygons(cellShapes(study.gridClass, GRID, styles))] : []),
          ...(sets.some((s) => s.x.length > 0) ? [points(sets.filter((s) => s.x.length > 0))] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: 'target sample and decision regions',
          x: { limits: [BOX.x[0], BOX.x[1]], label: '$x_1$' },
          y: { limits: [BOX.y[0], BOX.y[1]], label: '$x_2$' },
        },
      )
    },
    [study, stale, classColours],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const zeros = CLASSES.map(() => 0)
      return cartesian(
        [
          bars(CLASSES, [
            { name: 'target sample', values: study?.sampleShares ?? zeros, colour: t.fg },
            ...ESTIMATORS.map((e, i) => ({
              name: e.label,
              values: study?.estimates[i] ?? zeros,
              colour: estimatorColours[i] ?? t.fg,
            })),
          ]),
        ],
        { figure: fig, title: 'target class shares', y: { label: 'share', limits: [0, 1] } },
      )
    },
    [study, estimatorColours, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ESTIMATORS.map((e, i) => ({
              name: e.label,
              x: study ? SWEEP_SIZES : [],
              y: study?.sweep[i] ?? [],
              colour: estimatorColours[i] ?? t.fg,
              width: 2,
            })),
          ),
          ...(study
            ? [
                points(
                  ESTIMATORS.map((_, i) => ({
                    x: SWEEP_SIZES,
                    y: study.sweep[i] ?? [],
                    colour: estimatorColours[i] ?? t.fg,
                    size: 5,
                  })),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'target sample size', scale: 'log', limits: [40, 2500] },
          y: { label: 'mean total-variation error', limits: [0, 0.5] },
        },
      ),
    [study, estimatorColours, t],
  )

  const errors = study ? study.estimates.map((e) => tv(e, study.sampleShares)) : []

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating the target class shares"
      caption={`Three Gaussian classes with equal shares in the source. A multinomial logistic regression is trained on one source split and its confusion matrix is estimated on a second. The unlabelled target has the class shares set below. Left: target points coloured by their hidden class over the classifier's decision regions. Right: the target sample's class shares beside three estimates of them. Below: each estimator's total-variation error averaged over 25 target samples of each size, with the source and the classifier fixed (computed in the background). A temperature other than 1 miscalibrates the classifier's probabilities without changing its predicted labels; recalibration refits a temperature on the source split. Moving class 1 towards class 2 changes p(x | y) and breaks the label-shift assumption.`}
      controls={
        <>
          <NumberField
            label="target share, class 1"
            value={share1}
            onChange={(v) => set({ share1: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="target share, class 2"
            value={share2}
            onChange={(v) => set({ share2: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="target share, class 3"
            value={share3}
            onChange={(v) => set({ share3: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="separation of class means"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField
            label="temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.25}
            max={4}
            step={0.05}
          />
          <Toggle
            label="recalibrate on the source split"
            value={recalibrate}
            onChange={(v) => set({ recalibrate: v })}
          />
          <NumberField
            label="class 1 moved towards class 2"
            value={drift}
            onChange={(v) => set({ drift: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="rows in each source split"
            value={sourceSize}
            onChange={(v) => set({ sourceSize: v })}
            min={60}
            max={5000}
            step={10}
            integer
            ladder={[300, 1000, 3000]}
          />
          <NumberField
            label="target rows"
            value={targetSize}
            onChange={(v) => set({ targetSize: v })}
            min={30}
            max={5000}
            step={10}
            integer
            ladder={[100, 500, 2000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'target sample', value: triple(study?.sampleShares) },
        ...ESTIMATORS.map((e, i) => ({
          label: `${e.label} (error ${errors[i] === undefined ? '…' : formatNumber(errors[i])})`,
          value: triple(study?.estimates[i]),
        })),
        { label: 'condition number of Ĉ', value: study ? formatNumber(study.condition) : '…' },
        ...(study && study.fittedTemperature !== null
          ? [{ label: 'temperature after recalibration', value: formatNumber(study.fittedTemperature) }]
          : []),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
        <ResponsiveChart className="min-w-0" square build={buildBars} />
      </div>
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildSweep} />
    </FigureFrame>
  )
}
