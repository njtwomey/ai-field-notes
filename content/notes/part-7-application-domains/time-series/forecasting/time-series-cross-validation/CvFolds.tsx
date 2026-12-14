import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import { type Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'

const T = 60

type WindowKind = 'expanding' | 'sliding'
const WINDOWS: { value: WindowKind; label: string }[] = [
  { value: 'expanding', label: 'expanding' },
  { value: 'sliding', label: 'sliding' },
]

export function CvFolds() {
  const t = useTokens()
  const { values, set } = useParams({ windowKind: 'expanding' as WindowKind, initial: 24, horizon: 4, step: 4, gap: 0 })
  const { windowKind, initial, horizon, step, gap } = values

  const layout = useMemo(() => {
    const train: { x: number[]; y: number[] } = { x: [], y: [] }
    const skipped: { x: number[]; y: number[] } = { x: [], y: [] }
    const test: { x: number[]; y: number[] } = { x: [], y: [] }
    let folds = 0
    let trainPoints = 0
    // Origin n: the model is trained on data up to n and forecasts n + gap + 1 ... n + gap + horizon.
    for (let n = initial; n + gap + horizon <= T; n += step) {
      folds++
      const row = folds
      const start = windowKind === 'expanding' ? 1 : n - initial + 1
      for (let s = start; s <= n; s++) {
        train.x.push(s)
        train.y.push(row)
        trainPoints++
      }
      for (let s = n + 1; s <= n + gap; s++) {
        skipped.x.push(s)
        skipped.y.push(row)
      }
      for (let s = n + gap + 1; s <= n + gap + horizon; s++) {
        test.x.push(s)
        test.y.push(row)
      }
    }
    return { train, skipped, test, folds, trainPoints }
  }, [initial, horizon, step, gap, windowKind])

  const yRange = useHeldRange([0, Math.max(1, layout.folds) + 1])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'training', ...layout.train, colour: t.tab0, size: 6 },
            ...(layout.skipped.x.length > 0 ? [{ name: 'gap', ...layout.skipped, colour: t.tab1, size: 6 }] : []),
            { name: 'test', ...layout.test, colour: t.tab2, size: 6 },
          ]),
        ],
        { figure: fig, x: { label: 'time $t$', limits: [0, T + 1] }, y: { label: 'fold', limits: yRange } },
      ),
    [layout, t, yRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rolling-origin folds"
      caption={`Each row is one fold over a series of ${T} observations. The model is trained on the training points and forecasts the test points, which always lie after them. An expanding window keeps all past data; a sliding window keeps only the most recent observations, as many as the initial size. A gap between training and test data leaves out observations whose features or targets would overlap the test period. Every fold contributes one forecast at each horizon from 1 to $h$.`}
      controls={
        <>
          <Choice
            label="training window"
            value={windowKind}
            options={WINDOWS}
            onChange={(v) => set({ windowKind: v })}
          />
          <NumberField
            label="initial training size"
            value={initial}
            onChange={(v) => set({ initial: v })}
            min={10}
            max={40}
            step={1}
            integer
          />
          <NumberField
            label="forecast horizon $h$"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="step between origins"
            value={step}
            onChange={(v) => set({ step: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField label="gap" value={gap} onChange={(v) => set({ gap: v })} min={0} max={5} step={1} integer />
        </>
      }
      readouts={[
        { label: 'folds (model fits)', value: String(layout.folds) },
        { label: 'test forecasts', value: String(layout.folds * horizon) },
        { label: 'training points processed', value: String(layout.trainPoints) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
