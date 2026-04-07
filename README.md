# meg332 — assignment scripts

Python scripts for heat transfer, orbital mechanics, FSW, composite fins, Stirling engine, rolling sheet, and biomass pyrolysis models. Output is **tabular** (printed tables), not plots.

## Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- `pip` (usually bundled with Python)

## Fix: `ModuleNotFoundError: No module named 'numpy'`

Dependencies are not installed for the Python you are using. Use a **virtual environment** so installs are isolated and reproducible.

### 1. Create a virtual environment (once)

**Windows (PowerShell or Command Prompt), from this folder:**

```powershell
cd C:\Users\DELL\meg332
python -m venv .venv
```

**Git Bash (MINGW64):**

```bash
cd ~/meg332
python -m venv .venv
```

### 2. Activate the environment

**PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

If execution policy blocks this, run once (as Administrator optional):  
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

**Git Bash:**

```bash
source .venv/Scripts/activate
```

Your prompt should show `(.venv)`.

### 3. Install packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run a script

```bash
python Q4_composite_fin.py
```

Always run `python` **after** activating `.venv` so you use the interpreter that has NumPy/SciPy.

## Project layout (main scripts)

| File | Notes |
|------|--------|
| `Q1_fin_heat_transfer.py` | Fin; **numpy** only |
| `Q2_spacecraft_orbit.py` | Orbit; **numpy** |
| `Q3_FSW_stainless_steel.py` | FSW; **numpy** only |
| `Q4_composite_fin.py` | **numpy** |
| `Q5_dimensionless_composite_fin.py` | **numpy** |
| `Q6_stirling_engine.py` | **numpy** |
| `Q7_rolling_sheet.py` | **numpy** |
| `Q4567_composite_fin_stirling_rolling.py` | Runs Q4–Q7 in order |
| `Q8_biomass_pyrolysis.py` | **numpy** |

## Run all of Q4–Q7

```bash
python Q4567_composite_fin_stirling_rolling.py
```

## Deactivate the virtual environment

```bash
deactivate
```
