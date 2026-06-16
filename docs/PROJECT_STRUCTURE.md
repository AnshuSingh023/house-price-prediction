# Project Structure

This repo is organized by purpose so the Streamlit app stays easy to run and the training assets stay easy to find.

## `app.py`
- Main Streamlit frontend.
- Loads the production model from `models/`.
- Reads raw and processed data from `data/`.

## `data/raw/`
- `train.csv`
- `test.csv`
- `sample_submission.csv`
- `Energy_dataset.csv`
- `data_description.txt`

## `data/processed/`
- `train_processed.csv`
- `test_processed.csv`
- `processed_data.csv`

## `models/`
- `all_models.pkl`
- `final_pipeline.pkl`
- `gui_xgb_model.pkl`
- `gui_xgb_upgrade_model.pkl`
- `xgb_model.pkl`

## `notebooks/`
Active notebooks for exploration, preprocessing, and training.

## `reports/`
Saved analysis notes and summaries:
- `anova.txt`
- `correlation.txt`
- `housenotebook.txt`
- `gui_df = train_processed.copy().txt`

## `outputs/`
Generated artifacts such as:
- `submission.csv`

## `archive/`
Legacy or broken files that are kept for reference but are not part of the active workflow.

## Launch
- Double-click `launch_frontend.bat`
- Or run `python -m streamlit run app.py`
