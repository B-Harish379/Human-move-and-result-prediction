# Chess move analysis

A Streamlit app for exploring a chess position or PGN, viewing likely human moves, and estimating win/draw/loss probabilities.

## Uploading this project

Use Git from a terminal rather than GitHub's browser uploader. Install Git LFS and run `git lfs install` before `git add`; `.gitattributes` will then put the large runtime assets in LFS when you commit and push.

## Run locally

The app needs Python, the Python packages in `requirements.txt`, the Maia2 model weights, and Stockfish. Python 3.11 is a good starting point.

1. Install [Git LFS](https://git-lfs.com/) and run `git lfs install` before cloning. The Maia2 weights and bundled Windows Stockfish executable are stored with Git LFS.
2. Clone this repository and fetch its large files:

   ```powershell
   git lfs pull
   ```

3. From the repository folder, create and activate a virtual environment, install dependencies, and start the app:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run src/serving/app.py
   ```

On macOS or Linux, install Stockfish separately and make sure its executable is named `stockfish` and available on `PATH`; the bundled engine executable is for Windows.

The first detailed analysis loads Maia2, the trained prediction models, and Stockfish, so it may take a little while. The included featured examples can show their saved forecasts immediately.

## Repository contents

- `src/`, `tests/`, `checks/`, `requirements.txt`, and `pytest.ini`: application, project code, and tests.
- `src/models/model_a/checkpoints/` and `src/models/model_b/checkpoints/`: trained checkpoints used by the app.
- `src/models/maia2/rapid_model.pt` and the bundled Stockfish executable: runtime assets stored through Git LFS.
- `data/featured_positions.json`: example positions shown in the app.
- `data/classical_v4_fide_2024/ATTRIBUTION.txt`: data attribution.
- `results/` and the project guide PDF: supporting project documentation.

Raw game collections, generated training datasets, SQLite caches, logs, and your local saved positions are excluded; they are not required to run the app. Do not upload `.env` files or `.streamlit/secrets.toml`.

Before making the repository public, confirm that you may redistribute the Maia2 weights and any game data you choose to include. The Stockfish source and its license notice are in `engine/stockfish/`.
