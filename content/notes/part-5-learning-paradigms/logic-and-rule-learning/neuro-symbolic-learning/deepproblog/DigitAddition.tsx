import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import type { AdditionInput, AdditionResult } from './addition.stage'

const DIGITS = Array.from({ length: 10 }, (_, k) => k)
const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A digit classifier trained only on the sums of pairs of digit images, through the addition program, against a
 * network that predicts the sum directly and a classifier trained on the digit labels: accuracies per epoch and the
 * program-trained classifier's confusion matrix.
 */
export function DigitAddition() {
  const t = useTokens()
  const { values, set } = useParams({ pairs: 1000, epochs: 15, rate: 0.01, seed: 1 })
  const { pairs, epochs, rate, seed } = values

  const stages = useMemo(() => {
    const input: AdditionInput = { pairs, epochs, rate, seed }
    return [
      contentStage<undefined, AdditionResult>({
        name: 'learning digits from sums',
        module: 'deepproblog/addition',
        fn: 'trainAddition',
        input: () => input,
      }),
    ]
  }, [pairs, epochs, rate, seed])
  const job = useJob<AdditionResult>({ stages, inputs: [pairs, epochs, rate, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const buildCurves = useCallback(
    (fig: Figure) => {
      const x = result ? result.epochs : []
      const y = (v: number[] | undefined) => (result && v ? v : [])
      return cartesian(
        [
          lines([
            {
              name: 'digit accuracy, trained on sums through the program',
              x,
              y: y(result?.digitProgram),
              colour: t.tab0,
              width: 2.5,
            },
            {
              name: 'sum accuracy, trained on sums through the program',
              x,
              y: y(result?.sumProgram),
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
            },
            {
              name: 'digit accuracy, trained on digit labels',
              x,
              y: y(result?.digitSupervised),
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'sum accuracy, network predicting the sum',
              x,
              y: y(result?.sumDirect),
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy on held-out images and pairs',
          x: { label: 'epoch', limits: [0, Math.max(1, epochs)] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      )
    },
    [result, epochs, t],
  )

  const buildConfusion = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              heatmap(result.confusion, {
                x: DIGITS,
                y: DIGITS,
                smooth: 'cells',
                ramp: palette.sequential,
                label: 'held-out images',
                opacity: stale ? 0.5 : 1,
                cellText: (v, r, c) => `true ${r}, predicted ${c}: ${v}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title: 'digits predicted by the program-trained classifier',
          legend: false,
          x: { label: 'predicted digit', limits: [-0.5, 9.5], ticks: { interval: 1 } },
          y: { label: 'true digit', limits: [-0.5, 9.5], ticks: { interval: 1 } },
        },
      ),
    [result, stale],
  )

  const last = (v: number[] | undefined) => (v && v.length ? v[v.length - 1] : undefined)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning digits from sums"
      caption={`Pairs of 8×8 handwritten digit images (omai-engine's digits, 1,797 images; 500 held out) labelled only with the sum of their two digits, 0 to 18. Blue: one digit classifier, a 64-32-10 network, applied to both images; its two output distributions enter the program addition(X, Y, Z) :- digit(X, N1), digit(Y, N2), Z is N1 + N2, whose probability for the observed sum $Z$, $\\sum_{i + j = Z} p_1(i)\\, p_2(j)$ over digit pairs $(i, j)$, is maximised. Solid: how often the classifier names the digit of a held-out image, a label it never saw in training; dashed: how often the most probable sum is right on 250 held-out pairs. Orange: the same classifier trained on the digit labels of the same images, a reference with full supervision. Green, dashed: a 128-64-19 network that reads both images and predicts the sum directly. All three are trained in the worker by Adam with minibatches of 32. Through the program, the classifier approaches the fully supervised one; the direct network, which must discover addition from the data, stays far behind. Training length and rate are typed fields.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="training pairs"
            value={pairs}
            onChange={(v) => set({ pairs: v })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[100, 300, 1000, 3000]}
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[5, 15, 40]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0001}
            max={0.3}
            step={0.001}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'digit accuracy, trained on sums', value: fmt(last(result?.digitProgram)) },
        { label: 'digit accuracy, trained on digits', value: fmt(last(result?.digitSupervised)) },
        { label: 'sum accuracy, through the program', value: fmt(last(result?.sumProgram)) },
        { label: 'sum accuracy, direct network', value: fmt(last(result?.sumDirect)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={buildCurves} />
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={buildConfusion} />
      </div>
    </FigureFrame>
  )
}
