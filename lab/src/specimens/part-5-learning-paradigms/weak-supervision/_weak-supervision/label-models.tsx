/**
 * Showcase: from noisy labelling functions to labels. omai-engine's `labellingFunctions` draws votes from functions
 * with known accuracies and coverages; `majorityVote`, Dawid–Skene EM (`dawidSkeneAlgorithm`, every step) and the
 * data-programming label model (`labelModel`) run on them. The page compares each method's estimate of every
 * function's accuracy with the truth, and the accuracy of the labels each method assigns.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { labellingFunctions } from 'omai-engine/datasets'
import {
  dawidSkeneAlgorithm,
  labelModel,
  labellingMatrixSummary,
  majorityVote,
  type DawidSkeneState,
} from 'omai-engine/learn'
import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const SHOWN = 60
const EM_STEPS = 30
const CLASS_NAMES = ['class 1', 'class 2', 'class 3', 'class 4']
const classColour = (t: Tokens, c: number) => [t.tab0, t.tab1, t.tab2, t.tab3][c] ?? t.fg

/** The share of labels equal to the truth; a tie (-1) counts one half. */
function accuracyOf(labels: readonly number[], truth: readonly number[]): number {
  let right = 0
  for (let i = 0; i < truth.length; i++) right += labels[i] === -1 ? 0.5 : labels[i] === truth[i] ? 1 : 0
  return right / Math.max(1, truth.length)
}

/** The most probable class of each row of an [n, k] posterior. */
function argmaxRows(p: ArrayLike<number>, n: number, k: number): number[] {
  return Array.from({ length: n }, (_, i) => {
    let b = 0
    for (let c = 1; c < k; c++) if ((p[i * k + c] ?? 0) > (p[i * k + b] ?? 0)) b = c
    return b
  })
}

export function LabelModelShowcase() {
  const t = useTokens()
  const { values, set } = useParams({ n: 600, classes: 2, seed: 1, functions: 10, low: 0.55, high: 0.95, copies: 0 })
  const { n, classes, seed, functions, low, high, copies } = values
  const classIds = useMemo(() => Array.from({ length: classes }, (_, c) => c), [classes])
  const data = useMemo(() => {
    const g = generate(labellingFunctions, {
      knobs: {
        n,
        classes,
        functions,
        minAccuracy: Math.min(low, high),
        maxAccuracy: Math.max(low, high),
        duplicates: copies,
      },
      key: keyFromPath(seed, 'lab-label-models'),
    })
    const truth = Array.from(toFlat(g.data.y))
    // Features for the picture only (the generator's features are the votes): class c around a point on a circle,
    // neighbouring classes 3 standard deviations apart.
    const radius = 1.5 / Math.sin(Math.PI / classes)
    const z = toFlat(normal(keyFromPath(seed, 'lab-label-models-features'), [n, 2]))
    const xy = truth.map((c, i) => [
      radius * Math.cos((2 * Math.PI * c) / classes) + (z[2 * i] ?? 0),
      radius * Math.sin((2 * Math.PI * c) / classes) + (z[2 * i + 1] ?? 0),
    ])
    return { votes: g.data.x, truth, xy }
  }, [n, classes, seed, functions, copies, low, high])
  const m = data.votes.shape[1] ?? 0
  const report = useMemo(() => {
    const { votes, truth } = data
    const flat = toFlat(votes)
    const states: DawidSkeneState[] = Array.from(
      iterate(
        dawidSkeneAlgorithm(votes, {
          mode: 'full',
          classes: classIds,
          smoothing: 1e-3,
          maxIter: EM_STEPS,
          tol: 0,
          mSteps: 1,
        }),
        { maxSteps: EM_STEPS },
      ),
      (s) => s.state,
    )
    // Dawid–Skene's accuracy of function j: its confusion diagonal, weighted by the posterior of the items it votes on.
    const dsAccuracy = (s: DawidSkeneState) =>
      Array.from({ length: m }, (_, j) => {
        let num = 0
        let den = 0
        for (let i = 0; i < n; i++) {
          if ((flat[i * m + j] ?? -1) < 0) continue
          den++
          for (let c = 0; c < classes; c++)
            num += (s.posterior[i * classes + c] ?? 0) * (s.confusions[(j * classes + c) * classes + c] ?? 0)
        }
        return den > 0 ? num / den : NaN
      })
    const frames = states.map((s) => ({
      step: s.iter,
      accuracy: dsAccuracy(s),
      labelAccuracy: accuracyOf(argmaxRows(s.posterior, n, classes), truth),
      logLikelihood: s.logLikelihood,
    }))
    const fitted = labelModel({ classes: classIds }).fit({ x: votes })
    const lmLabels = argmaxRows(fitted.posterior.flat(), n, classes)
    return {
      frames,
      empiricalAccuracy: labellingMatrixSummary(votes, { classes: classIds, truth }).accuracy ?? [],
      labelModelAccuracy: fitted.accuracies,
      lmLabels,
      accuracy: {
        majority: accuracyOf(majorityVote(votes, { classes: classIds }).labels, truth),
        dawidSkene: frames[frames.length - 1]?.labelAccuracy ?? NaN,
        labelModel: accuracyOf(lmLabels, truth),
      },
    }
  }, [data, classIds, classes, n, m])
  const playback = usePlayback(report.frames.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [report, pause, seek])
  const step = Math.min(playback.frame, report.frames.length - 1)
  const frame = report.frames[step]
  const trueAcc = report.empiricalAccuracy

  const estimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'perfect estimate', x: [0, 1], y: [0, 1], colour: t.fg, dash: 'dashed', width: 1 }]),
          points([
            { name: 'label model', x: [...trueAcc], y: [...report.labelModelAccuracy], colour: t.tab2, size: 9 },
            { name: `Dawid–Skene, step ${step}`, x: [...trueAcc], y: frame?.accuracy ?? [], colour: t.tab3, size: 9 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: 'estimated against true accuracy',
          x: { label: 'true accuracy of the function', limits: [0, 1.02] },
          y: { label: 'estimated accuracy', limits: [0, 1.02] },
        },
      ),
    [t, trueAcc, report, frame, step],
  )
  // The first examples' votes, one cell per (example, function); 0 codes an abstention, c + 1 a vote for class c.
  const shown = Math.min(SHOWN, n)
  const votesChart = useCallback(
    (fig: Figure) => {
      const flat = toFlat(data.votes)
      const z = Array.from({ length: shown }, (_, r) => {
        const i = shown - 1 - r
        return Array.from({ length: m }, (_, j) => (flat[i * m + j] ?? -1) + 1)
      })
      return cartesian(
        [
          heatmap(z, {
            x: [0, Math.max(1, m - 1)],
            y: [0, shown - 1],
            smooth: 'cells',
            ramp: [t.bg, ...classIds.map((c) => classColour(t, c))],
            range: [0, classes],
            colourBar: false,
            cellText: (v) => (v === 0 ? 'abstained' : (CLASS_NAMES[v - 1] ?? '')),
          }),
        ],
        {
          figure: fig,
          title: `votes of the first ${shown} examples`,
          x: { label: 'labelling function', limits: [-0.5, m - 0.5], format: (v: number) => String(Math.round(v)) },
          y: {
            label: 'example',
            limits: [-0.5, shown - 0.5],
            format: (v: number) => String(shown - 1 - Math.round(v)),
          },
        },
      )
    },
    [data, shown, m, t, classIds, classes],
  )
  const steps = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Dawid–Skene',
              x: report.frames.map((f) => f.step),
              y: report.frames.map((f) => f.labelAccuracy),
              colour: t.tab3,
            },
            {
              name: 'majority vote',
              x: [0, EM_STEPS],
              y: [report.accuracy.majority, report.accuracy.majority],
              colour: t.tab0,
              dash: 'dashed',
            },
            {
              name: 'label model',
              x: [0, EM_STEPS],
              y: [report.accuracy.labelModel, report.accuracy.labelModel],
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'how good are the labels',
          x: { label: 'Dawid–Skene EM step', limits: [0, EM_STEPS] },
          y: { label: 'accuracy of the labels' },
        },
      ),
    [report, t],
  )
  const fit = useMemo(() => {
    const xs = data.xy.map((p) => p[0] ?? 0)
    const ys = data.xy.map((p) => p[1] ?? 0)
    return [Math.min(...xs, ...ys) - 0.5, Math.max(...xs, ...ys) + 0.5] as const
  }, [data])
  const box = useHeldRange(fit, JSON.stringify([classes, seed, n]))
  const scatter = useCallback(
    (fig: Figure) => {
      const wrong = report.lmLabels.flatMap((l, i) => (l !== data.truth[i] ? [i] : []))
      return cartesian(
        [
          points(
            classIds.map((c) => {
              const ids = report.lmLabels.flatMap((l, i) => (l === c ? [i] : []))
              return {
                name: `labelled ${CLASS_NAMES[c] ?? ''}`,
                x: ids.map((i) => data.xy[i]?.[0] ?? NaN),
                y: ids.map((i) => data.xy[i]?.[1] ?? NaN),
                colour: classColour(t, c),
                size: 6,
              }
            }),
          ),
          ...(wrong.length > 0
            ? [
                points([
                  {
                    name: 'wrong label',
                    x: wrong.map((i) => data.xy[i]?.[0] ?? NaN),
                    y: wrong.map((i) => data.xy[i]?.[1] ?? NaN),
                    colour: t.fg,
                    symbol: 'emptyCircle',
                    size: 11,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: 'the label model’s labels',
          x: { label: 'x₁', limits: box },
          y: { label: 'x₂', limits: box },
        },
      )
    },
    [report, data, classIds, t, box],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weak supervision: from noisy labelling functions to labels"
      purpose="No example has a label, yet the agreements between labelling functions reveal how accurate each one is; a label model that weighs each function by its estimated accuracy labels the data better than a majority vote."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · examples" columns={3}>
            <NumberField
              label="examples"
              value={n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={5000}
              integer
              ladder={[200, 600, 2000]}
            />
            <NumberField
              label="classes"
              value={classes}
              onChange={(v) => set({ classes: v })}
              min={2}
              max={4}
              integer
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · labelling functions" columns={4}>
            <NumberField
              label="functions"
              value={functions}
              onChange={(v) => set({ functions: v })}
              min={2}
              max={30}
              integer
              ladder={[4, 10, 20]}
            />
            <NumberField
              label="accuracy from"
              value={low}
              onChange={(v) => set({ low: v })}
              min={0}
              max={1}
              step={0.01}
              ladder={[0.4, 0.55, 0.7]}
            />
            <NumberField
              label="accuracy to"
              value={high}
              onChange={(v) => set({ high: v })}
              min={0}
              max={1}
              step={0.01}
              ladder={[0.8, 0.95, 0.99]}
            />
            <NumberField
              label="copies of function 1"
              value={copies}
              onChange={(v) => set({ copies: v })}
              min={0}
              max={10}
              integer
              ladder={[0, 2, 4]}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(f) => `EM step ${f}`} />
        </div>
      }
      readouts={[
        { label: 'majority vote', value: f3(report.accuracy.majority) },
        { label: 'Dawid–Skene (final)', value: f3(report.accuracy.dawidSkene) },
        { label: 'label model', value: f3(report.accuracy.labelModel) },
        { label: `Dawid–Skene at step ${step}`, value: f3(frame?.labelAccuracy) },
        { label: 'log-likelihood', value: f3(frame?.logLikelihood) },
      ]}
      caption={`omai-engine labellingFunctions: ${n} examples in ${classes} classes and ${functions} functions${copies ? ` plus ${copies} copies of function 1` : ''}, each voting with a coverage in [0.2, 0.8] and, when it votes, right with an accuracy drawn from [${Math.min(low, high)}, ${Math.max(low, high)}]. The models see the votes alone: majorityVote, dawidSkeneAlgorithm (full confusion matrices, stepped) and labelModel (accuracies from the agreement moments). Top left: each function's accuracy estimated by the label model (fixed) and by Dawid–Skene at the EM step on the player, against its accuracy on the data; the diagonal is a perfect estimate. Top right: the votes of the first ${shown} examples (colour: the class voted, blank: abstained). Bottom left: the accuracy of each method's labels against the hidden truth, Dawid–Skene step by step (ties count one half); drag the step marker or play from step 0. Bottom right: the examples (features drawn for the picture, one Gaussian per class) coloured by the label model's label, ringed where it is wrong.${copies ? ' Copies break the label models’ assumption that functions err independently: they count one function several times.' : ''}`}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart square build={estimates} />
        <ResponsiveChart square build={votesChart} />
        <ResponsiveChart
          square
          build={steps}
          overlay={
            <DraggableLine
              axis="x"
              value={step}
              min={0}
              max={EM_STEPS}
              step={1}
              label="EM step"
              onChange={(v) => seek(Math.round(v))}
            />
          }
        />
        <ResponsiveChart square build={scatter} />
      </div>
    </FigureFrame>
  )
}
