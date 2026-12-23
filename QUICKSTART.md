# BilingualSense AI - Quick Start

## Running the App

```bash
cd "d:\ann lab project\BilingualSense-AI"
streamlit run app/streamlit_app.py
```

The app will open in your default browser at `http://localhost:8501`

## Navigation

### 🏠 Home
- Overview of the BilingualSense AI project
- Dataset statistics (Training, Validation, Test, External Test)
- Sentiment class distribution
- Model performance comparison cards
- 3-step workflow visualization
- **CTA button**: "Try the Analyzer" → opens Analyzer page

### 🔍 Analyzer
- **Left column**: Model selector + text input
- **Right column**: Prediction result with probability bars
- Supports: TF-IDF + LogReg (Baseline), TF-IDF + ANN, BiLSTM
- Real-time sentiment analysis for English and Roman Urdu text
- Uncalibrated probability scores displayed

### 📊 Metrics
- Split selector: Validation / Test / External test
- Overview cards: Samples, Best Accuracy, Best Macro-F1, Avg Macro-F1
- **3 tabs**:
  1. Comparison: Bar charts + data table
  2. Per-Class F1: Line chart across sentiment classes
  3. Confusion Matrices: Visual matrices for each model
- BiLSTM training curves
- Generalization gap warnings
- Dataset context information

### ℹ About
- Sentiment label descriptions (Negative, Neutral, Positive)
- Model descriptions (Baseline, ANN, BiLSTM)
- Data & preprocessing details
- Limitations cards with icons
- Grounded next steps

## Theme

**Wine/Pink/Teal Dashboard**
- Background: Dark wine (`#142427`)
- Primary: Pink (`#DA7B93`)
- Secondary: Teal (`#376E6F`)
- Accent: Bright teal (`#6FC3B0`)
- Typography: Space Grotesk + JetBrains Mono
- Icons: Material Icons (outlined)

## Assets

Located in `app/assets/`:
- `bilingualsense_logo.svg` - Used in sidebar
- `app_icon.svg` - Available for browser tab icon
- `bilingualsense_cover.png` - Used on home page

## Data Sources

All data is read from actual files (no mock data):
- `data/splits/split_summary.json` - Dataset statistics
- `data/splits/label_map.json` - Label mapping
- `reports/model_comparison.csv` - Model metrics
- `reports/bilstm_metrics.json` - BiLSTM-specific metrics
- `reports/*_confusion_*.png` - Confusion matrices
- `reports/bilstm_training_curves.png` - Training visualization

## Browser Support

Modern browsers with:
- CSS Grid
- CSS Custom Properties
- Flexbox
- Material Icons (requires internet for font CDN)

## Troubleshooting

### App won't start
```bash
# Check Streamlit installation
pip install streamlit==1.68.0

# Check all dependencies
pip install -r requirements.txt
```

### Assets not loading
Verify assets exist:
```bash
ls app/assets/
# Should show: bilingualsense_logo.svg, app_icon.svg, bilingualsense_cover.png
```

### Data not showing
Verify data files exist:
```bash
ls data/splits/
ls reports/
```

### Port already in use
```bash
# Use a different port
streamlit run app/streamlit_app.py --server.port 8502
```

## Development

### Modify theme colors
Edit `app/theme.py` and `.streamlit/config.toml`

### Update components
- `app/components/home.py` - Home page
- `app/components/analyzer.py` - Analyzer page
- `app/components/metrics_page.py` - Metrics page
- `app/components/limitations.py` - About page

### Model logic (DO NOT MODIFY)
- `src/` - All model training and inference code
- Prediction logic in analyzer component uses existing models

## Support

For issues with:
- **UI/Design**: Check `UI_REDESIGN_SUMMARY.md`
- **Models**: Check original project documentation
- **Data**: Verify reports/ and data/splits/ folders

## Version

- **UI Version**: 1.0.0
- **Streamlit**: 1.68.0
- **Theme**: Wine/Pink/Teal Dashboard
- **Last Updated**: 2024
