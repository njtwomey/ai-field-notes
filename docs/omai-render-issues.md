# omai-render 0.1.15: faults found by the visual review

Each section: what goes wrong, where in the omai-render source, a minimal reproduction, the expected behaviour and the
affected pages (slugs of the field notes). The site does not work around these figure by figure. Paths are relative to
the package root (`node_modules/omai-render/src`).

Two candidates from the brief were reclassified as site faults after reading the source:

- Truncated Select/Choice values ("three roun…"): `Select` and `Choice` take `width="auto"` (`controlWidth`,
  `react/controls/classes.ts`), which sizes them to their content, and the site uses it on 108 controls already. The
  default 176 px of a `Controls` row (`DEFAULT_CONTROL_WIDTH`, `react/controls/defaultWidth.ts`) is a defaults
  question omai may want to revisit (a select could take at least 176 px and grow to its longest option), but it is not
  a drawing fault.
- Point labels clipped at the right edge: `points` has `labelPosition: 'left'`. Labels of `referenceLines` have no
  such option, so they stay here as cause (d).

## (a) A chart title is drawn under the legend

What goes wrong: `chartFrame` (`charts/plot.ts`) places the title at `left: 8, top: 4` and the legend at the top right
(`right: fig.padding.right`). Nothing keeps them apart: a legend that is wider than the room right of the title runs
over the title, and `layout` (`charts/plot.ts`), which wraps a long legend and grows the top padding for the extra rows,
measures the legend against the whole figure width (`fig.width - padding.left - padding.right`), not the width left
over by the title. The first legend row and the title then share one line and overprint. A wrapped legend also pushes
the plot down by one type line per extra row, so a narrow panel with a three-row legend loses a large share of its
height (hold-out-validation).

Reproduction:

```ts
import { cartesian, lines } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
cartesian(
  [
    lines([
      { name: 'leave-one-out error', x: [0, 1], y: [0, 1] },
      { name: 'true error', x: [0, 1], y: [1, 0] },
      { name: 'empirical Bayes λ', x: [0, 1], y: [0.5, 0.5] },
    ]),
  ],
  { figure: figure({ width: 340 }), title: 'cross-validation and the truth' },
)
```

Expected: the title and the legend never overlap. Either the legend is measured against the width right of the title
(and wraps onto further rows, below the title row, when it does not fit), or a chart with a title puts the legend on its
own row under the title and grows the top padding for it.

Affected (32): spectral-clustering, digital-images, multi-table-data, hold-out-validation, bayesian-information-criterion,
zero-inflated-learner-models, repeated-and-monte-carlo-cross-validation, entropy-search, generalisation-gap,
model-predictive-control-with-learned-models, robustness-and-calibration-of-pretrained-representations,
randomised-and-incremental-principal-component-analysis, extreme-value-theory-for-anomalies, diffusion-distillation,
koopman-operator-learning, molecular-property-prediction-with-graph-networks,
neighbour-sampling-and-scalable-graph-networks, flow-matching, feature-construction, image-preprocessing,
empirical-bayes-for-hyperparameters, leave-one-out-cross-validation,
pareto-smoothed-importance-sampling-leave-one-out, label-shift-and-target-shift, factor-analysis,
universal-differential-equations, retrieval-pipelines-for-language-models, denoising-diffusion-implicit-models,
stochastic-interpolants, graph-laplacian-and-graph-fourier-transform, anchors, conditional-variational-autoencoder.

## (c) Ticks of a value axis with `ticks.interval` start at the axis minimum

What goes wrong: `panelParts` (`charts/plot.ts`, the `axis` helper) passes `min`, `max` and `interval` straight to
ECharts. With an explicit interval ECharts puts the ticks at `min + k·interval`, not at multiples of the interval, so
an integer axis padded to `[0.4, 12.6]` is ticked at 0.4, 1.4, 2.4, … and a heat map's cell-edge range `[0.5, 8.5]` at
0.5, 1.5, …. Figures pad an integer axis so the first and last marks are not on the frame; they pass the padding, not
the tick positions.

Reproduction (`npx tsx .scratch/omai-0.1.15/probes/fix-ticks.ts` in the site repository, ECharts 6.1.0):

```ts
cartesian([lines([{ x: [1, 12], y: [0, 1] }])], { x: { limits: [0.4, 12.6], ticks: { interval: 1 } } })
// ticks: 0.4 1.4 2.4 … 12.4 12.6
cartesian([lines([{ x: [1, 8], y: [0, 1] }])], { x: { limits: [0.5, 8.5], ticks: { interval: 1 } } })
// ticks: 0.5 1.5 … 8.5
```

Expected: ticks at the multiples of the interval inside the range (1, 2, …, 12), with the axis still running from 0.4
to 12.6. ECharts 6 can be given the positions (`axisTick.customValues` and `axisLabel.customValues`, computed from
`ceil(min / interval)·interval` up to `max`), or the min label suppressed with `showMinLabel: false` when the min is not
a multiple. An integer or category flag on `AxisSpec` that does the same would also serve.

Affected (18): bayesian-optimisation-and-hyperband (the epochs axis of BOHB's model budget: no labels),
retrieval-pipelines-for-language-models (the question-kind axis, limits [−0.5, 2.5]: no category names),
feature-construction, zero-inflated-learner-models and representation-similarity-measures (category names vanish: the
figures' formatters name only whole positions and every tick is at a half), multi-token-prediction, autoregressive-generative-models (figure 00: the side axis has no labels, its ticks at 4.8, 5.8, …
are blanked by the figure's whole-number formatter; figure 01: 1.4, 2.4, …), summarisation,
image-preprocessing, ordinal-classification-metrics, how-optimistic-is-the-best-cross-validation-score,
boolean-rule-learning, factor-analysis, discrete-diffusion, induction-heads-and-circuits, in-context-learning,
graph-laplacian-and-graph-fourier-transform (index k ticked 4, 9, 14, … from limits [−1, 30] with interval 5),
lambda-gradients (once the site asks for whole-item ticks on its padded axis).

## (d) Labels of `referenceLines` are clipped at the right edge

What goes wrong: `referenceLines` (`charts/functions.ts`) gives each labelled line an ECharts `markLine` label with the
default position, `end`: the text starts after the line's far end, outside the plotting box. For a horizontal line that
is the figure's right padding (20 px on `page`), so anything longer than about three characters is cut at the canvas
edge ("no context" reads "no", "best possible" reads "bes", "PPCA maximum" reads "PP"). For a vertical line it is the
band above the plot, where the chart's title is drawn ("pass 2" over "final loss of the returned configuration"). There
is no option for the label's position.

Reproduction:

```ts
cartesian([lines([{ x: [0, 10], y: [0, 1] }]), referenceLines({ y: [{ value: 0.8, label: 'best possible' }] })], {
  figure: figure(),
})
```

Expected: the label inside the plot, beside the line at its far end (ECharts `position: 'insideEndTop'`), or a
`labelPosition` option on `referenceLines`.

Affected (3): multi-token-prediction, bayesian-optimisation-and-hyperband (horizontal and vertical), factor-analysis.

## (e) `DraggableLine` is not drawn on a log axis

What goes wrong: without `span`, `DraggableLine` (`react/interaction/DraggableLine.tsx`) finds the line's pixel
position with `at(0)`, the projection of `(value, 0)` for a vertical line. On a log y axis 0 has no pixel:
`chartProjection` (`react/interaction/projection.ts`) gets NaN from `convertToPixel`, its fallback linear map was
learnt from `[0, 0]` and `[1, 1]` and is missing for the same reason, and the component returns `null`. The line and its
handle vanish although the figure passes everything correctly; captions that say "drag the vertical line" describe a
line that is not there.

Reproduction:

```tsx
<ResponsiveChart
  build={(fig) =>
    cartesian([lines([{ x: [1, 64], y: [1, 1e-4] }])], { figure: fig, y: { scale: 'log', limits: [1e-4, 1] } })
  }
  overlay={<DraggableLine axis="x" value={10} onChange={() => {}} />}
/>
```

Expected: the line spans the plotting box whatever the scale of the other axis: use the box (`projection.rect`) for the
ends and project only the line's own coordinate (for example project `(value, y)` with `y` the axis minimum, or any
finite value inside the range), and learn the fallback map from two points inside the axis ranges rather than from
`[0, 0]` and `[1, 1]`.

Affected (4): sparse-approximation (figures 00 and 01), zero-and-sharded-optimisers,
noise-injection-as-regularisation, extreme-value-theory-for-anomalies (the threshold line of the left, log-y panel;
the right panel's copy is drawn).

## (f) A named `rug` has a legend swatch in the wrong colour

What goes wrong: `rug` (`charts/points.ts`) draws a custom series whose ticks are stroked in `colour`, but the series
has no `color`, so a named rug's legend entry takes the next palette colour (tab10 blue) while its ticks are ink.
`columns` (`charts/bars.ts`) sets `color: colour` on its custom series and does not have the fault.

Reproduction:

```ts
cartesian([lines([{ name: 'density', x: [0, 1], y: [0, 1] }]), rug([0.2, 0.5], { name: 'data', colour: 'fg' })])
```

Expected: the legend swatch in the rug's colour (`color: colour` on the series).

Affected (1): expectation-propagation-clutter-problem.

## (g) The ends of a log axis are labelled beside the decade labels

What goes wrong: a fitted log range ends on 1, 2 or 5 times a power of ten (`logRange`, `charts/plot.ts`), and
`panelParts` sets `showMinLabel`/`showMaxLabel` only for linear axes, so ECharts labels the ends of a log axis as well
as its decades. An end at 5×10⁷ prints "5e7" a few pixels from "10⁸"; a top end of 5×10⁹ prints "5e9" over "10⁹". A
fixed end such as 65536 is printed through `formatNumber` with four significant digits as "65540", a value that is not
on the axis.

Reproduction:

```ts
cartesian([lines([{ x: [16, 65536], y: [100, 2e9] }])], {
  x: { scale: 'log', limits: [16, 65536] },
  y: { scale: 'log' },
})
```

Expected: on a log axis, show an end label only when it is a decade (or when it is far enough from the nearest decade
label not to collide), and print end values exactly (65536, or 6.6·10⁴).

Affected (2): decoder-only-transformers, long-convolution-models.

## (h) A vertical `DraggableLine`'s handle covers the panel title

What goes wrong: the handle of a vertical `DraggableLine` (`react/interaction/DraggableLine.tsx`) is centred on the
top end of the line, which is the top edge of the plotting box, so half of it sits in the band above the box, where the
chart's title is drawn (`chartFrame`, `charts/plot.ts`, `top: 4`). When the line is near the left of the panel the
handle covers the end of the title.

Reproduction: a `cartesian` chart with `title: 'spectrum'` and a `DraggableLine axis="x"` at a value near the left of
the x range (graph-laplacian-and-graph-fourier-transform, Graph frequencies, at k = 1).

Expected: the handle stays inside the plotting box (its top edge at the box's top), or the title band leaves room for
it when an overlay has handles.

Affected (3): graph-laplacian-and-graph-fourier-transform, stochastic-interpolants,
extreme-value-theory-for-anomalies.
