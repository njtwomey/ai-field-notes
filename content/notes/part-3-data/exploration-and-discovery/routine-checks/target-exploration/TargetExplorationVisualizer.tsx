import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ProbeModeOption = 'distribution' | 'temporal' | 'screening'

const PROBE_MODE_OPTIONS: { value: ProbeModeOption; label: string }[] = [
  { value: 'distribution', label: 'Distribution & Skew (Zero-Inflation & Long Tails)' },
  { value: 'temporal', label: 'Temporal Stability (Drift, Seasonality, Policy Shifting)' },
  { value: 'screening', label: 'Single-Feature Screening (Predictive Power vs Leakage)' },
]

export function TargetExplorationVisualizer() {
  const { values, set } = useParams({
    probeMode: 'distribution' as ProbeModeOption,
    zeroInflation: 30,
    skewness: 1.4,
    policyShift: 12,
    leakStrength: 0.7,
  })

  const { probeMode, zeroInflation, skewness, policyShift, leakStrength } = values

  const results = useMemo(() => {
    if (probeMode === 'distribution') {
      const xVals: number[] = []
      const yVals: number[] = []
      const zeroFrac = zeroInflation / 100

      // Spike at 0
      xVals.push(0)
      yVals.push(zeroFrac * 70)

      for (let x = 0.2; x <= 10; x += 0.2) {
        xVals.push(x)
        const logx = Math.log(x)
        const dens =
          (1 - zeroFrac) *
          (1 / (x * skewness * Math.sqrt(2 * Math.PI))) *
          Math.exp(-Math.pow(logx - 0.8, 2) / (2 * skewness * skewness))
        yVals.push(dens * 50)
      }

      return {
        x: xVals,
        y: yVals,
        f3Auc: 50.0,
        threshold: xVals.map(() => 0),
      }
    } else if (probeMode === 'temporal') {
      const weeks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
      const baseRate = 18.0
      const rates = weeks.map((w) => {
        const season = 4.0 * Math.sin((w / 12) * 2 * Math.PI * 2)
        const shift = w >= 6 ? policyShift : 0
        return Math.max(1, Math.min(60, baseRate + season + shift))
      })

      return {
        x: weeks,
        y: rates,
        f3Auc: 50.0,
        threshold: weeks.map(() => baseRate),
      }
    } else {
      // screening
      const featureIdxs = [1, 2, 3, 4, 5]
      const f3Auc = 52.0 + 46.0 * leakStrength
      const aucs = [58.0, 69.0, f3Auc, 54.0, 50.0]
      const thresh = featureIdxs.map(() => 85.0)

      return {
        x: featureIdxs,
        y: aucs,
        f3Auc,
        threshold: thresh,
      }
    }
  }, [probeMode, zeroInflation, skewness, policyShift, leakStrength])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Observed Target Pattern', x: results.x, y: results.y, colour: t.tab0, width: 2.5 }]),
          points([
            {
              name: 'Data Points',
              x: results.x,
              y: results.y,
              colour: results.f3Auc > 85 && probeMode === 'screening' ? t.tab1 : t.tab0,
              size: 7,
            },
          ]),
          ...(probeMode === 'screening'
            ? [
                lines([
                  {
                    name: 'Leakage Threshold (85% AUC)',
                    x: results.x,
                    y: results.threshold,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Target Diagnostics Profile',
          x: {
            label:
              probeMode === 'distribution'
                ? 'Target Variable Value (y)'
                : probeMode === 'temporal'
                  ? 'Time Period (Calendar Weeks)'
                  : 'Feature Index (1: Tenure, 2: Activity, 3: Suspect Flag, 4: Device, 5: Noise)',
            limits: (probeMode === 'distribution'
              ? [-0.5, 10.5]
              : probeMode === 'temporal'
                ? [0.5, 12.5]
                : [0.5, 5.5]) as [number, number],
          },
          y: {
            label:
              probeMode === 'distribution'
                ? 'Density / Frequency (%)'
                : probeMode === 'temporal'
                  ? 'Positive Class Rate (%)'
                  : 'Univariate ROC-AUC (%)',
            limits: (probeMode === 'distribution' ? [0, 80] : probeMode === 'temporal' ? [0, 50] : [45, 102]) as [
              number,
              number,
            ],
          },
        },
      ),
    [results, probeMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Target Variable Diagnostic Explorer"
      caption="Interactive exploration of target characteristics: zero-inflation & skewness transformations, temporal base-rate regime shifts, and single-feature leakage screening."
      controls={
        <>
          <Select
            label="diagnostic lens"
            value={probeMode}
            options={PROBE_MODE_OPTIONS}
            onChange={(v) => set({ probeMode: v })}
          />
          <NumberField
            label="zero-inflation % (point mass at y=0)"
            value={zeroInflation}
            onChange={(v) => set({ zeroInflation: v })}
            min={0}
            max={70}
            step={5}
            integer
          />
          <NumberField
            label="continuous right-tail skewness"
            value={skewness}
            onChange={(v) => set({ skewness: v })}
            min={0.4}
            max={2.5}
            step={0.1}
          />
          <NumberField
            label="week-6 policy step jump (% pts)"
            value={policyShift}
            onChange={(v) => set({ policyShift: v })}
            min={-25}
            max={25}
            step={2}
            integer
          />
          <NumberField
            label="post-outcome leakage in feature 3"
            value={leakStrength}
            onChange={(v) => set({ leakStrength: v })}
            min={0.0}
            max={1.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        ...(probeMode === 'distribution'
          ? [
              { label: 'Zero Spike Mass', value: `${zeroInflation}%` },
              {
                label: 'Hurdle Recommendation',
                value: zeroInflation > 20 ? 'Two-stage hurdle or Tweedie loss' : 'Standard regression suffices',
              },
              { label: 'Tail Skewness', value: `${skewness.toFixed(1)}` },
            ]
          : []),
        ...(probeMode === 'temporal'
          ? [
              { label: 'Policy Step Jump', value: `${policyShift > 0 ? '+' : ''}${policyShift}% pts` },
              {
                label: 'Stationarity Status',
                value:
                  Math.abs(policyShift) > 10 ? 'Non-stationary regime shift (use time split)' : 'Stationary trajectory',
              },
            ]
          : []),
        ...(probeMode === 'screening'
          ? [
              { label: 'Feature 3 Univariate AUC', value: `${results.f3Auc.toFixed(1)}%` },
              {
                label: 'Leakage Status',
                value: results.f3Auc > 85 ? 'CRITICAL LEAKAGE DETECTED (Feature 3)' : 'Plausible predictor',
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
