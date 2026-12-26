# gpu-runner

Runs scripts from any project on a rented machine and brings the results back: Google Colab for GPU work, or a free Kaggle CPU machine for jobs that need RAM.

| File | Purpose |
|---|---|
| `gpu.cmd` | The command you run from Windows |
| `gpu.py` | The helper itself (runs in WSL) |
| `usage_log.csv` | One line per run, created by the first run |

## Requirements

- Windows with WSL and an Ubuntu distribution. `gpu.cmd` expects the name `Ubuntu-24.04`; edit it if yours differs.
- [uv](https://docs.astral.sh/uv/) installed inside WSL.
- A Google account with Colab compute units for GPU runs, a Kaggle account for CPU runs, or both.

The examples use `C:\path\to\gpu-runner`; replace it with the folder you cloned this into.

## Sign in (once)

1. Open https://colab.research.google.com in your browser with the Google account that has the AI plan, and accept the terms if asked.
2. Let the CLI remember your sign-in. Ubuntu on WSL has no password store, so without this step it asks you to sign in for every command. In PowerShell:

   ```powershell
   wsl -d Ubuntu-24.04 -- bash -lc "uv tool install --force google-colab-cli --with keyrings.alt"
   ```

   This keeps the sign-in token **unencrypted** in your Ubuntu home folder (`~/.local/share/python_keyring/`). Anyone who can use your Windows account could read it.
3. Sign in. Open the link it prints, approve, and paste the code back:

   ```powershell
   wsl -d Ubuntu-24.04 -- bash -lc "colab usage"
   ```

4. Check it worked. This should show your balance without asking again:

   ```powershell
   C:\path\to\gpu-runner\gpu.cmd status
   ```

To sign out: `wsl -d Ubuntu-24.04 -- bash -lc "colab logout"`.

## Kaggle sign in (once)

You need a Kaggle account. In PowerShell, run these, open the link the second one prints, approve, and paste the code back if asked:

```powershell
wsl -d Ubuntu-24.04 -- bash -lc "uv tool install kaggle"
wsl -d Ubuntu-24.04 -- bash -lc "kaggle auth login --no-launch-browser"
```

`gpu.cmd status` should then say `Kaggle: signed in`. To sign out, use `kaggle auth revoke` in the same way.

## Use

From a project's folder:

```powershell
# Preview: shows the upload, worst-case cost and balance. Starts nothing.
C:\path\to\gpu-runner\gpu.cmd run --gpu L4 --hours 1 --max-units 4 -- python train.py

# The same with --yes before the -- starts the GPU.
C:\path\to\gpu-runner\gpu.cmd run --gpu L4 --hours 1 --max-units 4 --yes -- python train.py
```

Your script should write its results to `out/`. They come back in `colab_runs/<session>/`.

### Kaggle, for RAM instead of a GPU

```powershell
# Preview. Add --yes before the -- to run it.
C:\path\to\gpu-runner\gpu.cmd kaggle --hours 2 -- python prepare.py
```

This gives 4 CPU cores and 30 GB of RAM for up to 11 hours and uses no Colab units. Results come back in `kaggle_runs/<name>/`.

- Your files are uploaded to Kaggle as a **private** dataset and notebook. Both are deleted once the results are verified. If anything fails they are kept, and the helper says so.
- The job runs on Kaggle's side, so it continues if this laptop sleeps or you press Ctrl+C. Collect it later with `gpu.cmd fetch kaggle:<name>`.
- The helper cannot stop a Kaggle run. Cancel it on the notebook's page; otherwise it ends at its time limit.

Other commands: `status`, `fetch SESSION`, `stop SESSION`, and `run --help` for all options.

## What protects your units

- A run is refused if its worst case exceeds `--max-units`, checked first against estimated rates and again against the live rate.
- The job is killed at `--hours`, and the GPU is released when the job ends, fails or is interrupted.
- The VM has its own timer that releases it 30 minutes after the job limit, even if this laptop is off.
- If results cannot be downloaded, the GPU is left running so you can retry, and the helper says so.
