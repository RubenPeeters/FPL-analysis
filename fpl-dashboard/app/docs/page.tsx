export default function DocsPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <h1 className="text-3xl font-bold text-gray-900">Documentation</h1>
      <p className="mt-4 text-gray-600">
        Methodology, model details, and technical implementation
      </p>

      <div className="mt-8 space-y-8">
        {/* Overview */}
        <div className="rounded-lg border bg-white p-6 shadow-sm">
          <h2 className="text-2xl font-semibold text-gray-900">Overview</h2>
          <p className="mt-4 text-gray-700">
            This project implements a Multi-Period Optimization (MPO) approach for
            Fantasy Premier League squad selection and transfer planning.
          </p>
          <p className="mt-2 text-gray-700">
            The system uses three different prediction models (Heuristic, LightGBM,
            and OpenFPL) to forecast player performance, then optimizes squad
            composition and transfer decisions over multiple gameweeks using Mixed
            Integer Linear Programming (MILP).
          </p>
        </div>

        {/* Predictors */}
        <div className="rounded-lg border bg-white p-6 shadow-sm">
          <h2 className="text-2xl font-semibold text-gray-900">Prediction Models</h2>
          <div className="mt-4 space-y-4">
            <div>
              <h3 className="font-semibold text-purple-700">Heuristic Predictor</h3>
              <p className="mt-1 text-sm text-gray-600">
                Weighted average of recent performance (3 gameweeks) with fixture
                difficulty adjustments. Simple but effective baseline.
              </p>
            </div>
            <div>
              <h3 className="font-semibold text-green-700">LightGBM Predictor</h3>
              <p className="mt-1 text-sm text-gray-600">
                Gradient boosted decision trees trained on historical player
                statistics, rolling averages, and match context features.
              </p>
            </div>
            <div>
              <h3 className="font-semibold text-blue-700">OpenFPL Predictor</h3>
              <p className="mt-1 text-sm text-gray-600">
                Advanced model integrating Understat xG/xA data with per-position
                neural networks for detailed performance forecasting.
              </p>
            </div>
          </div>
        </div>

        {/* Optimization */}
        <div className="rounded-lg border bg-white p-6 shadow-sm">
          <h2 className="text-2xl font-semibold text-gray-900">
            Optimization Approach
          </h2>
          <p className="mt-4 text-gray-700">
            The solver uses PuLP (Python Linear Programming) to optimize squad
            decisions across multiple gameweeks with constraints:
          </p>
          <ul className="mt-2 list-inside list-disc space-y-1 text-gray-700">
            <li>Budget: £100.0m total</li>
            <li>Squad composition: 2 GKP, 5 DEF, 5 MID, 3 FWD</li>
            <li>Max 3 players per team</li>
            <li>Free transfer accumulation (max 5)</li>
            <li>Transfer cost: -4 points per paid transfer</li>
            <li>Optional transfer regularization to reduce churn</li>
          </ul>
        </div>

        {/* Tech Stack */}
        <div className="rounded-lg border bg-white p-6 shadow-sm">
          <h2 className="text-2xl font-semibold text-gray-900">Technology Stack</h2>
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <div>
              <h3 className="font-semibold text-gray-900">Backend</h3>
              <ul className="mt-2 list-inside list-disc space-y-1 text-sm text-gray-600">
                <li>Python 3.10</li>
                <li>PuLP (MILP solver)</li>
                <li>LightGBM (ML model)</li>
                <li>pandas (data processing)</li>
              </ul>
            </div>
            <div>
              <h3 className="font-semibold text-gray-900">Dashboard</h3>
              <ul className="mt-2 list-inside list-disc space-y-1 text-sm text-gray-600">
                <li>Next.js 14 (React)</li>
                <li>TypeScript</li>
                <li>Tailwind CSS</li>
                <li>Recharts (visualization)</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
