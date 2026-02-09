# FPL Analysis Dashboard

Modern web dashboard for visualizing Fantasy Premier League analysis results, built with Next.js and deployed to GitHub Pages.

## Features

- 📊 **Interactive Backtests**: Compare predictor performance with charts and tables
- 👥 **Squad Management**: View current squad and transfer recommendations
- 🔬 **Research Tools**: Interactive parameter tuning and strategy simulation
- 📚 **Documentation**: Methodology and technical implementation details

## Tech Stack

- **Framework**: Next.js 14 (App Router)
- **Language**: TypeScript
- **Styling**: Tailwind CSS
- **Charts**: Recharts
- **Icons**: Lucide React
- **Deployment**: GitHub Pages (static export)

## Getting Started

### Prerequisites

- Node.js 18+
- npm

### Installation

```bash
# Install dependencies
npm install
```

### Data Export

Before running the dashboard, export data from your latest backtest:

```bash
# From the root FPL_analysis directory
python scripts/export_dashboard_data.py
```

This generates JSON files in `public/data/backtests/` from your latest strategy backtest CSV files.

### Development

```bash
# Run development server
npm run dev
```

Visit [http://localhost:3000](http://localhost:3000)

### Build for Production

```bash
# Build static site
npm run build

# Preview production build
npm run start
```

The static site is exported to the `out/` directory.

## Project Structure

```
fpl-dashboard/
├── app/                    # Next.js App Router pages
│   ├── page.tsx           # Home page
│   ├── backtests/         # Backtest analysis
│   ├── squad/             # Squad management
│   ├── research/          # Research tools
│   └── docs/              # Documentation
├── components/            # Reusable components
│   ├── Navigation.tsx
│   ├── BacktestChart.tsx
│   └── ComparisonTable.tsx
├── lib/                   # Utilities and types
│   ├── types.ts          # TypeScript definitions
│   ├── utils.ts          # Helper functions
│   └── data-loader.ts    # Data fetching
└── public/data/          # Static data (generated)
    └── backtests/        # Exported backtest JSON
```

## Deployment to GitHub Pages

The dashboard deploys automatically via GitHub Actions. See `.github/workflows/deploy.yml` for the configuration.

## License

Part of the FPL Analysis project.
