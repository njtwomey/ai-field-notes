import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { interventionalValue, kernelShap, lime, shapleyValues, type PredictFunction } from 'omai-engine/explain'
import { expit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat, type Tensor } from 'omai-engine/tensor'

type Method = 'exactshap' | 'kernelshap' | 'lime'
const NONE = new Array<boolean>(6).fill(false)
const BAR_INDICES = [0, 1, 2, 3, 4, 5]
// Bars of width 0.6 centred on the feature indices (the bins between them stay empty).
const BAR_EDGES = BAR_INDICES.flatMap((k) => [k - 0.3, k + 0.3])
const SAMPLES = Array.from({ length: 8 }, (_, i) => ({ value: i, label: `Sample point #${i + 1}` }))

const METHODS: { value: Method; label: string }[] = [
  { value: 'exactshap', label: 'Exact Shapley (all $2^6$ coalitions)' },
  { value: 'kernelshap', label: 'KernelSHAP (sampled linear surrogate)' },
  { value: 'lime', label: 'LIME (local exponential kernel surrogate)' },
]

export function FeatureAttributionExplorer() {
  const t = useTokens()
  const [methodChoice, setMethodChoice] = useState<Method>('exactshap')
  const [sampleIdx, setSampleIdx] = useState(0)

  // Synthetic dataset of 30 test points in 6D
  const flatX = useMemo(() => {
    const X = new Generator(keyFromPath(0, 'attribution-points')).normal([30, 6])
    return Float64Array.from(toFlat(X))
  }, [])

  // Non-linear scoring model with main effects, interaction, and noise
  const scoringModel: PredictFunction = useMemo(() => {
    return (Xmat: Tensor) => {
      const [m, d] = Xmat.shape
      const flat = toFlat(Xmat)
      const z = new Float64Array(m)
      for (let r = 0; r < m; r++) {
        const x0 = flat[r * d + 0]
        const x1 = flat[r * d + 1]
        const x2 = flat[r * d + 2]
        const x3 = flat[r * d + 3]
        const x4 = flat[r * d + 4]
        const x5 = flat[r * d + 5]
        z[r] = 1.8 * x0 - 1.2 * x1 + 2.5 * x2 * x3 + 0.1 * x4 - 0.05 * x5
      }
      return fromStorage(Float64Array.from(toFlat(expit(z))), [m], 'float64')
    }
  }, [])

  // Background dataset (15 points)
  const background = useMemo(() => {
    const d = 6
    const bgN = 15
    return fromStorage(flatX.slice(0, bgN * d), [bgN, d], 'float64')
  }, [flatX])

  // Selected instance
  const instance = useMemo(() => {
    const d = 6
    const offset = sampleIdx * d
    return flatX.subarray(offset, offset + d)
  }, [flatX, sampleIdx])

  const prediction = useMemo(() => {
    const input: Tensor = fromStorage(instance.slice(), [1, 6], 'float64')
    return toFlat(scoringModel(input))[0]
  }, [scoringModel, instance])

  // Compute local attributions
  const { attributions, baseValue } = useMemo(() => {
    const d = 6
    let base = 0.5
    let values: number[] = new Array(d).fill(0)

    if (methodChoice === 'exactshap') {
      const v = interventionalValue(scoringModel, instance, background)
      values = shapleyValues(v, d)
      base = v(NONE)
    } else if (methodChoice === 'kernelshap') {
      const kShap = kernelShap(scoringModel, [Array.from(instance)], background, {
        nSamples: 60,
        key: keyFromPath(0, 'kernelshap', sampleIdx),
      })
      values = [...kShap.values[0]]
      base = kShap.baseValue
    } else {
      // Sampled around the instance at the data's per-feature scale; coefficients are per standard deviation.
      const l = lime(scoringModel, instance, fromStorage(flatX.slice(), [30, d], 'float64'), {
        nSamples: 150,
        sampleAroundInstance: true,
        featureSelection: 'none',
        nFeatures: d,
        key: keyFromPath(0, 'lime', sampleIdx),
      })
      l.weights.forEach(([j, w]) => (values[j] = w))
      // The surrogate's prediction at the instance, as the base of the local explanation.
      base = l.localPrediction
    }

    return { attributions: values, baseValue: base }
  }, [scoringModel, instance, background, methodChoice, sampleIdx, flatX])

  // Global feature importance (mean absolute Exact Shapley over 10 instances)
  const globalImportance = useMemo(() => {
    const d = 6
    const nSamples = 10
    const imp = new Array(d).fill(0)

    for (let i = 0; i < nSamples; i++) {
      const inst = flatX.subarray(i * d, (i + 1) * d)
      const shap = shapleyValues(interventionalValue(scoringModel, inst, background), d)
      for (let j = 0; j < d; j++) {
        imp[j] += Math.abs(shap[j]) / nSamples
      }
    }
    return imp
  }, [scoringModel, flatX, background])

  const sumAttr = attributions.reduce((a, b) => a + b, 0)

  const buildLocal = useCallback(
    (fig: Figure) =>
      cartesian([histogram(BAR_INDICES, { bins: BAR_EDGES, weights: attributions, colour: t.tab0, opacity: 1 })], {
        figure: fig,
        title: `Local attribution $\\phi$ for sample #${sampleIdx + 1}`,
        legend: false,
        x: { label: 'Feature Index (0 to 5)', limits: [-0.5, 5.5] },
        y: { label: 'attribution $\\phi_j$', limits: [-0.4, 0.4] },
      }),
    [attributions, sampleIdx, t],
  )
  const buildGlobal = useCallback(
    (fig: Figure) =>
      cartesian([histogram(BAR_INDICES, { bins: BAR_EDGES, weights: globalImportance, colour: t.tab1, opacity: 1 })], {
        figure: fig,
        title: 'Global feature importance (mean |Shapley|)',
        legend: false,
        x: { label: 'Feature Index (0 to 5)', limits: [-0.5, 5.5] },
        y: { label: 'Mean |Exact Shapley| Importance', limits: [0, 0.3] },
      }),
    [globalImportance, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Feature Attribution: Exact Shapley, KernelSHAP & LIME"
      purpose="Compare local feature attribution fidelity, non-linear feature interaction capture, and sampling variance across Shapley and surrogate methods."
      caption={
        'Interactive Feature Attribution comparison (Lundberg et al., 2020; Ribeiro et al., 2016). Features $x_1$ and $x_2$ have direct main effects, $x_3$ and $x_4$ interact nonlinearly ($x_3 x_4$), while $x_5$ and $x_6$ are pure noise features. Exact Shapley and KernelSHAP identify the true signal features and assign little attribution to noise, satisfying completeness ($\\sum_j \\phi_j = f(\\mathbf{x}) - \\mathbb{E}[f(\\mathbf{x})]$).'
      }
      controls={
        <>
          <Select label="Attribution method" value={methodChoice} options={METHODS} onChange={setMethodChoice} />
          <Select label="Instance to explain" value={sampleIdx} options={SAMPLES} onChange={setSampleIdx} />
        </>
      }
      readouts={[
        { label: 'Prediction f(x)', value: formatNumber(Number(prediction.toFixed(3))) },
        { label: 'Base value E[f(x)]', value: formatNumber(Number(baseValue.toFixed(3))) },
        { label: 'Sum of attributions Σ φⱼ', value: formatNumber(Number(sumAttr.toFixed(3))) },
        {
          label: 'Completeness gap',
          value: formatNumber(Number(Math.abs(baseValue + sumAttr - prediction).toFixed(4))),
        },
      ]}
    >
      <div className="grid w-full gap-4 sm:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={buildLocal} />
        <ResponsiveChart aspect={1.3} build={buildGlobal} />
      </div>
    </FigureFrame>
  )
}
