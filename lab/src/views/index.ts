/** Generic views of omai objects. Each module appends its own exports here. */
export { formatValue } from './format'
export { StateTree } from './StateTree'
export { type StepState, TracePanel, type TracePanelProps } from './TraceView'
export { type ReferenceMoments, SamplesPanel, type SamplesPanelProps } from './SamplesView'
export {
  TensorMeta,
  TensorPanel,
  type TensorPanelProps,
  TensorModePanel,
  type TensorModePanelProps,
} from './TensorView'
export {
  choiceOption,
  defaultOptions,
  kindOf,
  numberOption,
  registeredViews,
  registerKind,
  registerView,
  toggleOption,
  viewFor,
  type OptionValues,
  type ViewContext,
  type ViewDef,
  type ViewOption,
  type ViewOptions,
} from './registry'
export { QuickFigure, Show, type QuickFigureProps } from './Show'
export { quickFigure } from './quick-figure'
export { MatrixDecompositionPanel, type MatrixDecompositionPanelProps } from './MatrixDecompositionView'
export { ComputationGraphPanel, type ComputationGraphPanelProps } from './ComputationGraphView'
export { ProgramView, type ProgramViewProps } from './ProgramView'
export { TableauView, type TableauViewProps } from './TableauView'
export { DistributionPanel, type DistributionPanelProps } from './DistributionView'
export { distributionRange } from './distribution-range'
export {
  curve,
  type Curve,
  CurveChart,
  type CurveChartProps,
  type CurveName,
  CurvePanel,
  type CurvePanelProps,
  evaluationCurve,
} from './CurveView'
export { type FitModel, FitPanel, type FitPanelProps } from './FitView'
export { CrossValidationPanel, type CrossValidationPanelProps } from './CrossValidationView'
export { GraphView, type GraphViewProps, type PerItem } from './GraphView'
export { PlateView, type PlateViewProps } from './PlateView'
export { FactorGraphView, type FactorGraphViewProps } from './FactorGraphView'
export { ChainPanel, type ChainPanelProps } from './ChainView'
export { ElboPanel, type ElboPanelProps } from './ElboView'
export { ParamsPanel, type ParamsPanelProps } from './ParamsView'
export { type DecisionModel, DecisionRegionPanel, type DecisionRegionPanelProps } from './DecisionRegionView'
export { DendrogramPanel, type DendrogramPanelProps } from './DendrogramView'
export { DatasetPanel, type DatasetPanelProps } from './DatasetView'
export { useDatasetSeries } from './dataset-series'
export { ContingencyTableView, type ContingencyTableViewProps } from './ContingencyTableView'
export { useClassTable, type ClassTable, type ClassTableInput } from './class-table'
export { ClassLegend } from './ClassLegend'
export { PairPlotPanel, type PairPlotPanelProps } from './PairPlotView'
export { ParallelCoordinatesPanel, type ParallelCoordinatesPanelProps } from './ParallelCoordinatesView'
export { AndrewsCurvesPanel, type AndrewsCurvesPanelProps } from './AndrewsCurvesView'
export { histogramBars, type HistogramBars } from './histogram'
export { HypothesisTestPanel, type HypothesisTestPanelProps } from './HypothesisTestView'
export { AttentionPanel, type AttentionPanelProps } from './AttentionView'
export { attentionPattern, type AttentionPattern } from './attention-pattern'
export { TrainControls, type TrainControlsProps } from './TrainControls'
export { useTrainedRun, type TrainedRun } from './useTrainedRun'
export {
  type CrfHistory,
  CrfOptimiserControls,
  CrfTrainingPlots,
  CrfWeightPlots,
  FiringFeatureList,
  parseTemplates,
  TemplateCells,
  TemplateEditor,
  type ParsedTemplates,
} from './crf/CrfViews'
export {
  CRF_BATCHES,
  CRF_OPTIMISERS,
  crfHyper,
  crfOptimiserDefaults,
  crfOptimiserFields,
  crfTrainingOptions,
  describeOptimiser,
  type CrfOptimiser,
  type CrfOptimiserValue,
  type CrfTraining,
} from './crf/optimiser'
export {
  CLASSIFICATION_CASES,
  datasetChoice,
  REGRESSION_CASES,
  type DatasetCase,
  type DatasetChoice,
  type DatasetKnobs,
  type DatasetSpec,
  type DatasetValue,
} from './dataset-choice'
export { optimiserField, optimiserLabel, trainingMethodOf, type OptimiserFieldOptions } from './optimiser-field'
